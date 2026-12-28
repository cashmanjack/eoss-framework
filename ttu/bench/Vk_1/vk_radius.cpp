// Vulkan compute ray query radius search (Vk_1, 2026-12-28). Same boxes (point +- r, Morton sorted order as hw_host), same radius, same output (count and ids per query) as the OptiX program.
//   vk_radius GPU_UUID SPV PTS Q N_Q R CAP REPS SUSTAIN_S OUT.json [--tiny] [--nosort]
// The device is chosen by UUID (Vulkan ignores CUDA_VISIBLE_DEVICES) and must have no other compute process (checked by the runner with nvidia-smi). Results are checked against a CPU grid reference for every query.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <ctime>

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
struct f4 { float x, y, z, w; };
static unsigned fbits(float x) { unsigned u; memcpy(&u, &x, 4); return u; }
static float bitsf(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static double mono() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static unsigned long long spread3(unsigned long long v) { v &= 0x1fffff; v = (v | v << 32) & 0x1f00000000ffffULL; v = (v | v << 16) & 0x1f0000ff0000ffULL; v = (v | v << 8) & (0x100f00f0ull << 32 | 0x0f00f00full); v = (v | v << 4) & (0x10c30c3ull << 32 | 0x0c30c30cull); v = (v | v << 2) & (0x1249249ull << 32 | 0x49249249ull); return v; }
static float d2of(const f4 &p, const f4 &q) { const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; return fmaf(dz, dz, fmaf(dy, dy, dx * dx)); }

static std::vector<std::vector<unsigned>> reference(const std::vector<f4> &P, const std::vector<f4> &Q, float r, float r2)
{
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (const auto &p : P) { const float v[3] = {p.x, p.y, p.z}; for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], v[a]); hi[a] = std::max(hi[a], v[a]); } }
    long long G[3]; double cs[3];
    for (int a = 0; a < 3; ++a) { const double ext = std::max((double)hi[a] - lo[a], 1e-9); G[a] = std::max(1LL, std::min(2048LL, (long long)std::floor(ext / r))); cs[a] = ext / G[a]; }
    auto ci = [&](double v, int a) { long long c = (long long)std::floor((v - lo[a]) / cs[a]); return std::min(G[a] - 1, std::max(0LL, c)); };
    std::vector<std::pair<unsigned long long, unsigned>> K(P.size());
    for (size_t i = 0; i < P.size(); ++i) K[i] = {(unsigned long long)((ci(P[i].x, 0) * G[1] + ci(P[i].y, 1)) * G[2] + ci(P[i].z, 2)), (unsigned)i};
    std::sort(K.begin(), K.end());
    std::vector<f4> S(P.size()); for (size_t i = 0; i < P.size(); ++i) S[i] = P[K[i].second];
    std::vector<std::vector<unsigned>> out(Q.size());
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency()); std::vector<std::thread> th; const double w = (double)r * 1.001;
    for (unsigned t = 0; t < nt; ++t) th.emplace_back([&, t]() {
        for (size_t qi = t; qi < Q.size(); qi += nt) {
            const f4 q = Q[qi];
            for (long long x = ci(q.x - w, 0); x <= ci(q.x + w, 0); ++x) for (long long y = ci(q.y - w, 1); y <= ci(q.y + w, 1); ++y) {
                const unsigned long long k0 = (unsigned long long)((x * G[1] + y) * G[2] + ci(q.z - w, 2)), k1 = (unsigned long long)((x * G[1] + y) * G[2] + ci(q.z + w, 2));
                for (auto it = std::lower_bound(K.begin(), K.end(), std::make_pair(k0, 0u)); it != K.end() && it->first <= k1; ++it) if (d2of(S[it - K.begin()], q) <= r2) out[qi].push_back(it->second);
            }
            std::sort(out[qi].begin(), out[qi].end());
        }
    });
    for (auto &t : th) t.join();
    return out;
}

static VkPhysicalDevice pd; static VkDevice dev; static VkPhysicalDeviceMemoryProperties mp;
static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags f) { for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & f) == f) return i; fprintf(stderr, "no memory type\n"); exit(2); }
struct Buf { VkBuffer b = 0; VkDeviceMemory m = 0; VkDeviceAddress a = 0; size_t n = 0; };
static Buf mkbuf(size_t n, VkBufferUsageFlags u, VkMemoryPropertyFlags f, PFN_vkGetBufferDeviceAddressKHR gba)
{
    Buf B; B.n = n; VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = n; bi.usage = u | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK(vkCreateBuffer(dev, &bi, nullptr, &B.b)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, B.b, &mr);
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.pNext = &fi; ai.allocationSize = mr.size; ai.memoryTypeIndex = memtype(mr.memoryTypeBits, f);
    VK(vkAllocateMemory(dev, &ai, nullptr, &B.m)); VK(vkBindBufferMemory(dev, B.b, B.m, 0));
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; da.buffer = B.b; B.a = gba(dev, &da); return B;
}
static std::vector<f4> load3(const char *f, size_t maxn) { FILE *pf = fopen(f, "r"); if (!pf) { fprintf(stderr, "cannot read %s\n", f); exit(2); } std::vector<f4> v; float x, y, z; while (v.size() < maxn && fscanf(pf, "%f,%f,%f", &x, &y, &z) == 3) v.push_back({x, y, z, 0.f}); fclose(pf); return v; }

int main(int argc, char **argv)
{
    if (argc < 11) { fprintf(stderr, "usage: GPU_UUID SPV PTS Q N_Q R CAP REPS SUSTAIN_S OUT.json [--tiny] [--nosort]\n"); return 2; }
    const std::string uuid = argv[1]; const char *spvf = argv[2]; const size_t NQ = strtoull(argv[5], 0, 10); const float r = (float)atof(argv[6]); const unsigned cap = atoi(argv[7]); const int reps = atoi(argv[8]); const double sustain = atof(argv[9]);
    bool nosort = false; for (int a = 11; a < argc; ++a) if (!strcmp(argv[a], "--nosort")) nosort = true;
    { FILE *t = fopen(argv[10], "rb"); if (t) { fclose(t); fprintf(stderr, "output exists\n"); return 2; } }
    std::vector<f4> P = load3(argv[3], 1u << 28), Q = load3(argv[4], NQ); if (Q.size() < NQ) { fprintf(stderr, "short query file\n"); return 2; }
    const size_t npts = P.size(); const float r2 = r * r; const unsigned S = cap + 16;
    std::vector<unsigned> order(npts); for (size_t i = 0; i < npts; ++i) order[i] = (unsigned)i;
    if (!nosort) {
        float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (const auto &p : P) { const float v[3] = {p.x, p.y, p.z}; for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], v[a]); hi[a] = std::max(hi[a], v[a]); } }
        const double ext = std::max({(double)hi[0] - lo[0], (double)hi[1] - lo[1], (double)hi[2] - lo[2], 1e-9});
        std::vector<std::pair<unsigned long long, unsigned>> key(npts);
        for (size_t i = 0; i < npts; ++i) { auto g = [&](float v, int a) { return (unsigned long long)(((double)v - lo[a]) / ext * 2097151.0); }; key[i] = {spread3(g(P[i].x, 0)) | spread3(g(P[i].y, 1)) << 1 | spread3(g(P[i].z, 2)) << 2, (unsigned)i}; }
        std::sort(key.begin(), key.end()); for (size_t i = 0; i < npts; ++i) order[i] = key[i].second;
    }
    std::vector<f4> Ps(npts); std::vector<float> bb(npts * 6);
    for (size_t i = 0; i < npts; ++i) { const f4 &p = P[order[i]]; Ps[i] = {p.x, p.y, p.z, bitsf(order[i])}; bb[i * 6 + 0] = p.x - r; bb[i * 6 + 1] = p.y - r; bb[i * 6 + 2] = p.z - r; bb[i * 6 + 3] = p.x + r; bb[i * 6 + 4] = p.y + r; bb[i * 6 + 5] = p.z + r; }
    // ---- instance, device by UUID ----
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app; VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr); std::vector<VkPhysicalDevice> pds(nd); vkEnumeratePhysicalDevices(inst, &nd, pds.data());
    pd = VK_NULL_HANDLE;
    for (auto d : pds) { VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES}; VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; p2.pNext = &idp; vkGetPhysicalDeviceProperties2(d, &p2);
        char s[64]; snprintf(s, sizeof s, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", idp.deviceUUID[0], idp.deviceUUID[1], idp.deviceUUID[2], idp.deviceUUID[3], idp.deviceUUID[4], idp.deviceUUID[5], idp.deviceUUID[6], idp.deviceUUID[7], idp.deviceUUID[8], idp.deviceUUID[9], idp.deviceUUID[10], idp.deviceUUID[11], idp.deviceUUID[12], idp.deviceUUID[13], idp.deviceUUID[14], idp.deviceUUID[15]);
        if (uuid == s) { pd = d; printf("device %s %s\n", p2.properties.deviceName, s); } }
    if (!pd) { fprintf(stderr, "no device with UUID %s\n", uuid.c_str()); return 2; }
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR}; VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; pp2.pNext = &asp; vkGetPhysicalDeviceProperties2(pd, &pp2);
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES}; bda.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR}; asf.accelerationStructure = VK_TRUE; asf.pNext = &bda;
    VkPhysicalDeviceRayQueryFeaturesKHR rqf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR}; rqf.rayQuery = VK_TRUE; rqf.pNext = &asf;
    const char *ext[] = {"VK_KHR_acceleration_structure", "VK_KHR_ray_query", "VK_KHR_deferred_host_operations", "VK_KHR_spirv_1_4", "VK_KHR_shader_float_controls"};
    float prio = 1.f; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr); std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
    uint32_t fam = 0; for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = i; break; }
    qi.queueFamilyIndex = fam; qi.queueCount = 1; qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &rqf; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qi; dci.enabledExtensionCount = 5; dci.ppEnabledExtensionNames = ext;
    VK(vkCreateDevice(pd, &dci, nullptr, &dev)); VkQueue queue; vkGetDeviceQueue(dev, fam, 0, &queue);
#define FN(n) auto n = (PFN_##n)vkGetDeviceProcAddr(dev, #n)
    auto vkGetBufferDeviceAddressKHR = (PFN_vkGetBufferDeviceAddressKHR)vkGetDeviceProcAddr(dev, "vkGetBufferDeviceAddress"); FN(vkCreateAccelerationStructureKHR); FN(vkGetAccelerationStructureBuildSizesKHR); FN(vkCmdBuildAccelerationStructuresKHR); FN(vkGetAccelerationStructureDeviceAddressKHR);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = fam; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; VkCommandPool pool; VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    auto oneshot = [&](auto rec) { VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1; VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &ai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VK(vkBeginCommandBuffer(cb, &bi)); rec(cb); VK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(queue)); vkFreeCommandBuffers(dev, pool, 1, &cb); };
    const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    auto upload = [&](const void *src, size_t n, VkBufferUsageFlags u) { Buf st = mkbuf(n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, HV, vkGetBufferDeviceAddressKHR); void *m; VK(vkMapMemory(dev, st.m, 0, n, 0, &m)); memcpy(m, src, n); vkUnmapMemory(dev, st.m);
        Buf d = mkbuf(n, u | VK_BUFFER_USAGE_TRANSFER_DST_BIT, DL, vkGetBufferDeviceAddressKHR); oneshot([&](VkCommandBuffer cb) { VkBufferCopy c{0, 0, n}; vkCmdCopyBuffer(cb, st.b, d.b, 1, &c); }); vkDestroyBuffer(dev, st.b, nullptr); vkFreeMemory(dev, st.m, nullptr); return d; };
    // ---- acceleration structures ----
    Buf dbb = upload(bb.data(), bb.size() * 4, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    auto build = [&](VkAccelerationStructureTypeKHR type, const VkAccelerationStructureGeometryKHR &g, uint32_t cnt, VkAccelerationStructureKHR &as, Buf &abuf) {
        VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR}; bgi.type = type; bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR; bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; bgi.geometryCount = 1; bgi.pGeometries = &g;
        VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR}; vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &cnt, &sz);
        abuf = mkbuf(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, DL, vkGetBufferDeviceAddressKHR);
        VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR}; ci.buffer = abuf.b; ci.size = sz.accelerationStructureSize; ci.type = type; VK(vkCreateAccelerationStructureKHR(dev, &ci, nullptr, &as));
        const size_t al = asp.minAccelerationStructureScratchOffsetAlignment; Buf scr = mkbuf(sz.buildScratchSize + al, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, DL, vkGetBufferDeviceAddressKHR);
        bgi.dstAccelerationStructure = as; bgi.scratchData.deviceAddress = (scr.a + al - 1) / al * al;
        VkAccelerationStructureBuildRangeInfoKHR ri{}; ri.primitiveCount = cnt; const VkAccelerationStructureBuildRangeInfoKHR *pri = &ri;
        oneshot([&](VkCommandBuffer cb) { vkCmdBuildAccelerationStructuresKHR(cb, 1, &bgi, &pri); });
        vkDestroyBuffer(dev, scr.b, nullptr); vkFreeMemory(dev, scr.m, nullptr); return sz.accelerationStructureSize; };
    VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR}; g.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR; g.flags = 0;
    g.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR; g.geometry.aabbs.data.deviceAddress = dbb.a; g.geometry.aabbs.stride = 24;
    VkAccelerationStructureKHR blas, tlas; Buf bbuf, tbuf;
    const double tb0 = mono(); const VkDeviceSize blas_bytes = build(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, g, (uint32_t)npts, blas, bbuf); const double blas_s = mono() - tb0;
    VkAccelerationStructureDeviceAddressInfoKHR dai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR}; dai.accelerationStructure = blas;
    VkAccelerationStructureInstanceKHR inst1{}; inst1.transform.matrix[0][0] = inst1.transform.matrix[1][1] = inst1.transform.matrix[2][2] = 1.f; inst1.mask = 0xFF; inst1.accelerationStructureReference = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai);
    Buf dinst = upload(&inst1, sizeof inst1, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
    VkAccelerationStructureGeometryKHR gt{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR}; gt.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR; gt.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR; gt.geometry.instances.data.deviceAddress = dinst.a;
    build(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, gt, 1, tlas, tbuf);
    printf("vulkan: %zu points, blas %llu bytes (built in %.1f ms), %zu queries, r %g\n", npts, (unsigned long long)blas_bytes, blas_s * 1e3, NQ, r);
    // ---- buffers, pipeline ----
    Buf dP = upload(Ps.data(), npts * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), dQ = upload(Q.data(), NQ * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    const size_t outn = (size_t)NQ * S * 4; Buf dO = mkbuf(outn, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, DL, vkGetBufferDeviceAddressKHR); Buf hO = mkbuf(outn, VK_BUFFER_USAGE_TRANSFER_DST_BIT, HV, vkGetBufferDeviceAddressKHR);
    VkDescriptorSetLayoutBinding bnd[4] = {}; for (int i = 0; i < 4; ++i) { bnd[i].binding = i; bnd[i].descriptorCount = 1; bnd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; bnd[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; }
    VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dsl.bindingCount = 4; dsl.pBindings = bnd; VkDescriptorSetLayout sl; VK(vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &sl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16}; VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &sl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr; VkPipelineLayout pl; VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    std::ifstream sf(spvf, std::ios::binary); std::stringstream ss; ss << sf.rdbuf(); const std::string spv = ss.str(); if (spv.empty()) { fprintf(stderr, "no spv\n"); return 2; }
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = spv.size(); smi.pCode = (const uint32_t *)spv.data(); VkShaderModule sm; VK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpci.layout = pl; cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr}; VkPipeline pipe; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    VkDescriptorPoolSize dps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}}; VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 2; dpi.pPoolSizes = dps; VkDescriptorPool dp; VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsa.descriptorPool = dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &sl; VkDescriptorSet ds; VK(vkAllocateDescriptorSets(dev, &dsa, &ds));
    VkWriteDescriptorSetAccelerationStructureKHR wa{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR}; wa.accelerationStructureCount = 1; wa.pAccelerationStructures = &tlas;
    VkDescriptorBufferInfo bi3[3] = {{dP.b, 0, VK_WHOLE_SIZE}, {dQ.b, 0, VK_WHOLE_SIZE}, {dO.b, 0, VK_WHOLE_SIZE}}; VkWriteDescriptorSet w[4] = {};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].pNext = &wa; w[0].dstSet = ds; w[0].dstBinding = 0; w[0].descriptorCount = 1; w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    for (int i = 1; i < 4; ++i) { w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bi3[i - 1]; }
    vkUpdateDescriptorSets(dev, 4, w, 0, nullptr);
    // ---- the timed command: clear the output, dispatch ----
    int LS = 64; { const char *p = strrchr(spvf, '_'); if (p) LS = atoi(p + 1); if (LS < 1) LS = 64; }
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2; VkQueryPool qp; VK(vkCreateQueryPool(dev, &qpi, nullptr, &qp));
    struct { float r2; uint32_t n, cap, S; } pc{r2, (uint32_t)NQ, cap, S};
    auto record = [&](VkCommandBuffer cb, bool stamp) {
        vkCmdFillBuffer(cb, dO.b, 0, VK_WHOLE_SIZE, 0x77777777u);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        if (stamp) { vkCmdResetQueryPool(cb, qp, 0, 2); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 0); }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr); vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
        vkCmdDispatch(cb, (uint32_t)((NQ + LS - 1) / LS), 1, 1);
        if (stamp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 1);
    };
    std::vector<double> ms;
    for (int k = 0; k < reps; ++k) { oneshot([&](VkCommandBuffer cb) { record(cb, true); }); uint64_t t[2]; VK(vkGetQueryPoolResults(dev, qp, 0, 2, 16, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)); ms.push_back((double)(t[1] - t[0]) * props.limits.timestampPeriod * 1e-6); }
    oneshot([&](VkCommandBuffer cb) { VkBufferCopy c{0, 0, outn}; vkCmdCopyBuffer(cb, dO.b, hO.b, 1, &c); });
    std::vector<unsigned> outv(outn / 4); { void *m; VK(vkMapMemory(dev, hO.m, 0, outn, 0, &m)); memcpy(outv.data(), m, outn); vkUnmapMemory(dev, hO.m); }
    // ---- check every query against the CPU reference ----
    std::vector<std::vector<unsigned>> ref = reference(P, Q, r, r2);
    size_t bad = 0, capped = 0; long long first = -1; double nb = 0;
    for (size_t i = 0; i < NQ; ++i) {
        const unsigned *a = &outv[i * S]; const auto &ex = ref[i]; nb += ex.size(); bool ok = a[0] == ex.size();
        if (ex.size() > cap) { ++capped; ok = false; } else if (ok) { std::vector<unsigned> x(a + 1, a + 1 + a[0]); std::sort(x.begin(), x.end()); ok = x == ex; }
        if (!ok) { ++bad; if (first < 0) { first = i; fprintf(stderr, "bad query %zu: count %u want %zu\n", i, a[0], ex.size()); } }
    }
    double t0 = 0, t1 = 0; long n_ = 0;
    if (sustain > 0) {   // back to back: clear + dispatch in one command buffer, for the parent's power sampler
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1; VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &ai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VK(vkBeginCommandBuffer(cb, &bi)); record(cb, false); VK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        t0 = mono(); while (mono() - t0 < sustain) { VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(queue)); ++n_; } t1 = mono();
    }
    FILE *jf = fopen(argv[10], "wx"); if (!jf) return 2;
    fprintf(jf, "{\"points\": %zu, \"queries\": %zu, \"r\": %.9g, \"cap\": %u, \"local_size\": %d, \"blas_bytes\": %llu, \"blas_build_ms\": %.3f, \"mean_neighbours\": %.4f, \"ms\": [", npts, NQ, r, cap, LS, (unsigned long long)blas_bytes, blas_s * 1e3, nb / NQ);
    for (size_t k = 0; k < ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", ms[k]);
    fprintf(jf, "], \"checked\": %zu, \"bad_vs_cpu\": %zu, \"capped\": %zu, \"first_bad\": %lld, \"sustain_t0\": %.6f, \"sustain_t1\": %.6f, \"sustain_launches\": %ld, \"clear_bytes\": %zu}\n", NQ, bad, capped, first, t0, t1, n_, outn); fclose(jf);
    printf("checked %zu queries, bad %zu, neighbours/q %.2f, ms (last) %.4f, device %s\n", NQ, bad, nb / NQ, ms.back(), props.deviceName);
    return bad ? 4 : 0;
}

// Layout_1 dumper (OptiX builds only, no launch, no TTU code): builds one compacted GAS in this process and copies our own buffer out.
//   dump OUT.gas default|fast soup:N
//   dump OUT.gas default|fast pts:N:R:SEED            (uniform points in [0,1)^3, box = point +- R)
//   dump OUT.gas default|fast file:CSV:N:R:SEED       (x,y,z lines; a seeded random subset of N lines kept in file order, all if N >= lines)
// Soup: the generator of setup3's soup:N (centers uniform [-1,1]^3, edge 3/cbrt(N), seed 1234). OUT.gas.json records the buffer's address. Files are never overwritten.
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    const std::string out = argv[1], how = argv[2], scene = argv[3];
    if (how != "default" && how != "fast") return 2;
    std::vector<std::string> a; { size_t p = 0; for (;;) { size_t q = scene.find(':', p); a.push_back(scene.substr(p, q - p)); if (q == std::string::npos) break; p = q + 1; } }
    std::vector<float> v; bool tri = a[0] == "soup"; size_t n = 0;
    if (tri) {
        n = strtoull(a[1].c_str(), 0, 10); const float e = 3.f / std::cbrt((float)n);
        std::mt19937 g(1234); std::uniform_real_distribution<float> U(-1.f, 1.f); v.reserve(n * 9);
        for (size_t i = 0; i < n; ++i) { float c[3]; for (int k = 0; k < 3; ++k) c[k] = U(g); for (int p = 0; p < 9; ++p) v.push_back(c[p % 3] + 0.5f * e * U(g)); }
    } else {
        std::vector<float> pts; float r; unsigned seed;
        if (a[0] == "pts") { n = strtoull(a[1].c_str(), 0, 10); r = (float)atof(a[2].c_str()); seed = atoi(a[3].c_str()); std::mt19937 g(seed); std::uniform_real_distribution<float> U(0.f, 1.f); pts.resize(n * 3); for (auto &x : pts) x = U(g); }
        else if (a[0] == "file") {
            n = strtoull(a[2].c_str(), 0, 10); r = (float)atof(a[3].c_str()); seed = atoi(a[4].c_str());
            FILE *f = fopen(a[1].c_str(), "r"); if (!f) return 2; float x, y, z; std::vector<float> all; while (fscanf(f, "%f,%f,%f", &x, &y, &z) == 3) { all.push_back(x); all.push_back(y); all.push_back(z); } fclose(f);
            const size_t m = all.size() / 3; if (n > m) n = m;
            std::vector<unsigned> id(m); for (size_t i = 0; i < m; ++i) id[i] = (unsigned)i; std::mt19937 g(seed); std::shuffle(id.begin(), id.end(), g); id.resize(n); std::sort(id.begin(), id.end());
            for (unsigned i : id) for (int k = 0; k < 3; ++k) pts.push_back(all[3 * i + k]);
        } else return 2;
        v.resize(n * 6); for (size_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) { v[6 * i + k] = pts[3 * i + k] - r; v[6 * i + 3 + k] = pts[3 * i + k] + r; }
    }
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr dv; CK(cudaMalloc((void **)&dv, v.size() * 4)); CK(cudaMemcpy((void *)dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    unsigned fl = OPTIX_GEOMETRY_FLAG_NONE; OptixBuildInput bi{};
    if (tri) { bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.numVertices = (unsigned)n * 3; bi.triangleArray.vertexBuffers = &dv; bi.triangleArray.flags = &fl; bi.triangleArray.numSbtRecords = 1; }
    else { bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES; bi.customPrimitiveArray.aabbBuffers = &dv; bi.customPrimitiveArray.numPrimitives = (unsigned)n; bi.customPrimitiveArray.strideInBytes = 24; bi.customPrimitiveArray.flags = &fl; bi.customPrimitiveArray.numSbtRecords = 1; }
    OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | (how == "fast" ? OPTIX_BUILD_FLAG_PREFER_FAST_BUILD : 0); ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, big, em; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void **)&big, bs.outputSizeInBytes)); CK(cudaMalloc((void **)&em, 8));
    OptixAccelEmitDesc ed{}; ed.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; ed.result = em; OptixTraversableHandle h, h2;
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, big, bs.outputSizeInBytes, &h, &ed, 1)); CK(cudaDeviceSynchronize());
    size_t cs = 0; CK(cudaMemcpy(&cs, (void *)em, 8, cudaMemcpyDeviceToHost)); CUdeviceptr gas; CK(cudaMalloc((void **)&gas, cs));
    OX(optixAccelCompact(ctx, 0, h, gas, cs, &h2)); CK(cudaDeviceSynchronize());
    std::vector<char> b(cs); CK(cudaMemcpy(b.data(), (void *)gas, cs, cudaMemcpyDeviceToHost));
    FILE *f = fopen(out.c_str(), "wbx"); if (!f) { fprintf(stderr, "refuse: %s exists\n", out.c_str()); return 2; } fwrite(b.data(), 1, cs, f); fclose(f);
    f = fopen((out + ".json").c_str(), "wx"); if (!f) return 2; fprintf(f, "{\"scene\": \"%s\", \"build\": \"%s\", \"prims\": %zu, \"triangles\": %d, \"address\": %llu, \"size\": %zu}\n", scene.c_str(), how.c_str(), n, tri ? 1 : 0, (unsigned long long)gas, cs); fclose(f);
    printf("%s %s: %zu prims, %zu bytes\n", scene.c_str(), how.c_str(), n, cs); return 0;
}

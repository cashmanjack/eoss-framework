// Host of the instance level benchmark: one triangle GAS, L single instance levels above it. usage: inst PTX  (prints one line per case)
#include <cuda_runtime.h>
#include <nvml.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include "inst.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cuda %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "optix %d at line %d %s\n", (int)r_, __LINE__, logbuf); exit(3); } } while (0)
static char logbuf[4096]; static size_t logsize;
#define LOG logbuf, (logsize = sizeof logbuf, &logsize)

static OptixTraversableHandle build(OptixDeviceContext ctx, const OptixBuildInput &bi) {
    OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes s{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &s));
    CUdeviceptr tmp, out; CK(cudaMalloc((void **)&tmp, s.tempSizeInBytes)); CK(cudaMalloc((void **)&out, s.outputSizeInBytes));
    OptixTraversableHandle h; OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, s.tempSizeInBytes, out, s.outputSizeInBytes, &h, nullptr, 0)); CK(cudaDeviceSynchronize()); CK(cudaFree((void *)tmp));
    return h;   // the buffer is kept until the process ends
}

int main(int argc, char **argv) {
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf(); const std::string ptx = ss.str();
    CK(cudaFree(0)); OX(optixInit());
    OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    unsigned maxdepth = 0; OX(optixDeviceContextGetProperty(ctx, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH, &maxdepth, 4));
    cudaDeviceProp dp; CK(cudaGetDeviceProperties(&dp, 0)); printf("DEVICE %s SMs %d max graph depth %u\n", dp.name, dp.multiProcessorCount, maxdepth);
    nvmlInit(); nvmlDevice_t nd; char bus[32]; CK(cudaDeviceGetPCIBusId(bus, 32, 0)); nvmlDeviceGetHandleByPciBusId(bus, &nd);
    const float v[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0}; CUdeviceptr dv; CK(cudaMalloc((void **)&dv, sizeof v)); CK(cudaMemcpy((void *)dv, v, sizeof v, cudaMemcpyHostToDevice));
    unsigned gf = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; OptixBuildInput tri{}; tri.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; tri.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    tri.triangleArray.numVertices = 3; tri.triangleArray.vertexBuffers = &dv; tri.triangleArray.flags = &gf; tri.triangleArray.numSbtRecords = 1;
    const OptixTraversableHandle gas = build(ctx, tri);
    const int NSM = dp.multiProcessorCount;
    const int Ls[] = {0, 1, 2, 3, 4, 8};
    // flags: 0 = any graph (the same for every L), 1 = the narrow flag an application would use (L 0 single GAS, L 1 single level instancing)
    for (int narrow = 0; narrow <= 1; ++narrow) for (int xf = 0; xf <= 1; ++xf) for (int L : Ls) {
        if ((narrow && L > 1) || (xf && L == 0)) continue;
        OptixTraversableHandle top = gas;
        for (int l = 0; l < L; ++l) {
            OptixInstance in{}; const float a = xf ? 3.0f * 3.14159265f / 180.0f : 0.0f, cx = 1.0f / 3.0f, cy = 1.0f / 3.0f;
            const float t[12] = {cosf(a), -sinf(a), 0, cx - cosf(a) * cx + sinf(a) * cy, sinf(a), cosf(a), 0, cy - sinf(a) * cx - cosf(a) * cy, 0, 0, 1, 0};
            memcpy(in.transform, t, sizeof t); in.visibilityMask = 255; in.traversableHandle = top;
            CUdeviceptr di; CK(cudaMalloc((void **)&di, sizeof in)); CK(cudaMemcpy((void *)di, &in, sizeof in, cudaMemcpyHostToDevice));
            OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES; bi.instanceArray.instances = di; bi.instanceArray.numInstances = 1; top = build(ctx, bi);
        }
        OptixModuleCompileOptions mo{}; OptixPipelineCompileOptions po{}; po.numPayloadValues = 1; po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "params";
        po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        po.traversableGraphFlags = !narrow ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY : L ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        OptixModule mod; OX(optixModuleCreate(ctx, &mo, &po, ptx.data(), ptx.size(), LOG, &mod));
        OptixProgramGroupDesc d[3] = {}; d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = mod; d[0].raygen.entryFunctionName = "__raygen__rg";
        d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = mod; d[1].miss.entryFunctionName = "__miss__ms";
        d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = mod; d[2].hitgroup.entryFunctionNameCH = "__closesthit__ch";
        OptixProgramGroupOptions go{}; OptixProgramGroup pg[3]; OX(optixProgramGroupCreate(ctx, d, 3, &go, LOG, pg));
        OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; OptixPipeline pipe; OX(optixPipelineCreate(ctx, &po, &lo, pg, 3, LOG, &pipe));
        OptixStackSizes st{}; for (auto &p : pg) OX(optixUtilAccumulateStackSizes(p, &st, pipe));
        unsigned a1, a2, a3; OX(optixUtilComputeStackSizes(&st, 1, 0, 0, &a1, &a2, &a3)); OX(optixPipelineSetStackSize(pipe, a1, a2, a3, L + 1));
        struct Rec { __align__(16) char h[32]; } r[3]; for (int k = 0; k < 3; ++k) OX(optixSbtRecordPackHeader(pg[k], &r[k]));
        CUdeviceptr dr; CK(cudaMalloc((void **)&dr, sizeof r)); CK(cudaMemcpy((void *)dr, r, sizeof r, cudaMemcpyHostToDevice));
        OptixShaderBindingTable sbt{}; sbt.raygenRecord = dr; sbt.missRecordBase = dr + sizeof(Rec); sbt.missRecordStrideInBytes = sizeof(Rec); sbt.missRecordCount = 1;
        sbt.hitgroupRecordBase = dr + 2 * sizeof(Rec); sbt.hitgroupRecordStrideInBytes = sizeof(Rec); sbt.hitgroupRecordCount = 1;
        for (int miss = 0; miss <= 1; ++miss) for (int sat = 0; sat <= 1; ++sat) {
            const unsigned W = sat ? (1u << 21) : 32u; const int T = sat ? 16 : 256;
            Params p{}; p.handle = top; p.traces = T; p.miss = miss; p.clocked = !sat;
            CK(cudaMalloc((void **)&p.cyc, 8ull * W)); CK(cudaMalloc((void **)&p.hits, 4ull * W)); CK(cudaMalloc((void **)&p.tsum, 4ull * W));
            CUdeviceptr dpm; CK(cudaMalloc((void **)&dpm, sizeof p)); CK(cudaMemcpy((void *)dpm, &p, sizeof p, cudaMemcpyHostToDevice));
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            std::vector<double> m; std::vector<unsigned> clocks; const int NR = sat ? 15 : 40;
            for (int it = 0; it < NR + 5; ++it) {
                CK(cudaEventRecord(e0)); OX(optixLaunch(pipe, 0, dpm, sizeof p, &sbt, W, 1, 1)); CK(cudaEventRecord(e1));
                unsigned mhz = 0; if (sat) nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &mhz);   // read while the launch runs
                CK(cudaDeviceSynchronize()); if (it < 5) continue;
                if (sat) { float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); m.push_back(ms); clocks.push_back(mhz); }
                else { std::vector<unsigned long long> c(W); CK(cudaMemcpy(c.data(), p.cyc, 8ull * W, cudaMemcpyDeviceToHost)); std::sort(c.begin(), c.end()); m.push_back((double)c[W / 2] / T); }
            }
            std::vector<unsigned> h(W); std::vector<float> ts(W); CK(cudaMemcpy(h.data(), p.hits, 4ull * W, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ts.data(), p.tsum, 4ull * W, cudaMemcpyDeviceToHost));
            size_t bad = 0; for (unsigned i = 0; i < W; ++i) bad += h[i] != (miss ? 0u : (unsigned)T) || (!miss && std::fabs(ts[i] - (float)T) > 1e-3f * T);
            std::sort(m.begin(), m.end()); const double med = m[m.size() / 2];
            double cyc = med, mhz = 0; if (sat) { std::sort(clocks.begin(), clocks.end()); mhz = clocks[clocks.size() / 2]; cyc = med * 1e-3 * mhz * 1e6 * NSM / ((double)W * T); }
            printf("CASE narrow %d xform %d L %d miss %d sat %d | cycles %.3f spread %.3f %.3f | ms %.4f mhz %.0f | bad %zu stack %u\n", narrow, xf, L, miss, sat, cyc,
                   sat ? cyc * m.front() / med : m.front(), sat ? cyc * m.back() / med : m.back(), sat ? med : 0.0, mhz, bad, a3);
            fflush(stdout);
            CK(cudaFree(p.cyc)); CK(cudaFree(p.hits)); CK(cudaFree(p.tsum)); CK(cudaFree((void *)dpm));
        }
        if (!narrow && L == 8) {   // control: are the rotating transforms applied?
            Params p{}; p.handle = top; p.traces = 4; p.miss = 2; p.clocked = 0;
            CK(cudaMalloc((void **)&p.hits, 128)); CK(cudaMalloc((void **)&p.tsum, 128));
            CUdeviceptr dpm; CK(cudaMalloc((void **)&dpm, sizeof p)); CK(cudaMemcpy((void *)dpm, &p, sizeof p, cudaMemcpyHostToDevice));
            OX(optixLaunch(pipe, 0, dpm, sizeof p, &sbt, 32, 1, 1)); CK(cudaDeviceSynchronize());
            unsigned h[32]; CK(cudaMemcpy(h, p.hits, 128, cudaMemcpyDeviceToHost)); unsigned n = 0; for (unsigned x : h) n += x;
            printf("CONTROL xform %d L %d hits %u of 128\n", xf, L, n);
        }
        OX(optixPipelineDestroy(pipe)); for (auto &g : pg) OX(optixProgramGroupDestroy(g)); OX(optixModuleDestroy(mod));
    }
    return 0;
}

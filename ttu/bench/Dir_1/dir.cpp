// usage: dir PTX POINTS.f32(float4) N RADIUS OUTPREFIX : one file of Out records per direction (0 +x, 1 +y, 2 +z, 3 random, 4 = +x again), all points as queries.
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "dir.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cuda %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "optix %d at line %d %s\n", (int)r_, __LINE__, logbuf); exit(3); } } while (0)
static char logbuf[4096]; static size_t logsize;
#define LOG logbuf, (logsize = sizeof logbuf, &logsize)

int main(int argc, char **argv) {
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf(); const std::string ptx = ss.str();
    const unsigned N = atoi(argv[3]); const float R = strtof(argv[4], nullptr);
    std::vector<float4> P(N); FILE *pf = fopen(argv[2], "rb"); if (!pf || fread(P.data(), 16, N, pf) != N) return 4; fclose(pf);
    std::vector<float> box(6ull * N);
    for (unsigned i = 0; i < N; ++i) { box[6 * i] = P[i].x - R; box[6 * i + 1] = P[i].y - R; box[6 * i + 2] = P[i].z - R; box[6 * i + 3] = P[i].x + R; box[6 * i + 4] = P[i].y + R; box[6 * i + 5] = P[i].z + R; }
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr dbox, dpts; CK(cudaMalloc((void **)&dbox, 24ull * N)); CK(cudaMemcpy((void *)dbox, box.data(), 24ull * N, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void **)&dpts, 16ull * N)); CK(cudaMemcpy((void *)dpts, P.data(), 16ull * N, cudaMemcpyHostToDevice));
    unsigned gf = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES; bi.customPrimitiveArray.aabbBuffers = &dbox;
    bi.customPrimitiveArray.numPrimitives = N; bi.customPrimitiveArray.flags = &gf; bi.customPrimitiveArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes s{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &s)); CUdeviceptr tmp, gas; CK(cudaMalloc((void **)&tmp, s.tempSizeInBytes)); CK(cudaMalloc((void **)&gas, s.outputSizeInBytes));
    OptixTraversableHandle h; OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, s.tempSizeInBytes, gas, s.outputSizeInBytes, &h, nullptr, 0)); CK(cudaDeviceSynchronize());
    OptixModuleCompileOptions mo{}; OptixPipelineCompileOptions po{}; po.numPayloadValues = 1; po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM; po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    OptixModule mod; OX(optixModuleCreate(ctx, &mo, &po, ptx.data(), ptx.size(), LOG, &mod));
    OptixProgramGroupDesc d[3] = {}; d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = mod; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = mod; d[1].miss.entryFunctionName = "__miss__ms";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleIS = mod; d[2].hitgroup.entryFunctionNameIS = "__intersection__is";
    OptixProgramGroupOptions go{}; OptixProgramGroup pg[3]; OX(optixProgramGroupCreate(ctx, d, 3, &go, LOG, pg));
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; OptixPipeline pipe; OX(optixPipelineCreate(ctx, &po, &lo, pg, 3, LOG, &pipe));
    OptixStackSizes st{}; for (auto &p : pg) OX(optixUtilAccumulateStackSizes(p, &st, pipe));
    unsigned a1, a2, a3; OX(optixUtilComputeStackSizes(&st, 1, 0, 0, &a1, &a2, &a3)); OX(optixPipelineSetStackSize(pipe, a1, a2, a3, 1));
    struct Rec { __align__(16) char h[32]; } r[3]; for (int k = 0; k < 3; ++k) OX(optixSbtRecordPackHeader(pg[k], &r[k]));
    CUdeviceptr dr; CK(cudaMalloc((void **)&dr, sizeof r)); CK(cudaMemcpy((void *)dr, r, sizeof r, cudaMemcpyHostToDevice));
    OptixShaderBindingTable sbt{}; sbt.raygenRecord = dr; sbt.missRecordBase = dr + sizeof(Rec); sbt.missRecordStrideInBytes = sizeof(Rec); sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = dr + 2 * sizeof(Rec); sbt.hitgroupRecordStrideInBytes = sizeof(Rec); sbt.hitgroupRecordCount = 1;
    const unsigned CH = 32768;
    Params p{}; p.handle = h; p.pts = (const float4 *)dpts; p.r = R; p.stride = 1; CK(cudaMalloc((void **)&p.out, sizeof(Out) * CH)); CK(cudaMalloc((void **)&p.list, sizeof(List) * CH));
    CUdeviceptr dp; CK(cudaMalloc((void **)&dp, sizeof p)); std::vector<Out> o(CH);
    for (int dir = 0; dir < 5; ++dir) {
        const std::string name = std::string(argv[5]) + "_d" + std::to_string(dir) + ".bin"; FILE *of = fopen(name.c_str(), "wbx"); if (!of) return 5;
        for (unsigned first = 0; first < N; first += CH) {
            const unsigned n = N - first < CH ? N - first : CH; p.first = first; p.dir = dir % 4;
            CK(cudaMemcpy((void *)dp, &p, sizeof p, cudaMemcpyHostToDevice)); OX(optixLaunch(pipe, 0, dp, sizeof p, &sbt, n, 1, 1)); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(o.data(), p.out, sizeof(Out) * n, cudaMemcpyDeviceToHost)); fwrite(o.data(), sizeof(Out), n, of);
        }
        fclose(of);
    }
    printf("done\n"); return 0;
}

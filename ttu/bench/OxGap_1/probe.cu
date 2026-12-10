// probe PTX SCENE.tris RAYS.bin OUT.bin W H    (OUT is opened with mode x)
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "probe.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "line %d: optix %d %s\n", __LINE__, (int)r_, log); exit(2); } } while (0)
static std::vector<char> slurp(const char *p) { std::ifstream f(p, std::ios::binary); if (!f) { fprintf(stderr, "cannot read %s\n", p); exit(2); } return {std::istreambuf_iterator<char>(f), {}}; }
int main(int argc, char **argv)
{
    if (argc != 7) { fprintf(stderr, "usage: probe PTX TRIS RAYS OUT W H\n"); return 2; }
    char log[8192] = {0}; size_t ls;
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContext ctx; OX(optixDeviceContextCreate(0, nullptr, &ctx));
    std::vector<char> tris = slurp(argv[2]), rays = slurp(argv[3]); const unsigned ntri = tris.size() / 36;
    CUdeviceptr dv, dr; CK(cudaMalloc((void **)&dv, tris.size())); CK(cudaMemcpy((void *)dv, tris.data(), tris.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc((void **)&dr, rays.size())); CK(cudaMemcpy((void *)dr, rays.data(), rays.size(), cudaMemcpyHostToDevice));
    OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; unsigned fl = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.numVertices = ntri * 3; bi.triangleArray.vertexBuffers = &dv; bi.triangleArray.flags = &fl; bi.triangleArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION; ao.operation = OPTIX_BUILD_OPERATION_BUILD; OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, out, dsz; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void **)&out, bs.outputSizeInBytes)); CK(cudaMalloc((void **)&dsz, 8));
    OptixAccelEmitDesc em{}; em.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; em.result = dsz; OptixTraversableHandle h0, h;
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, out, bs.outputSizeInBytes, &h0, &em, 1)); CK(cudaDeviceSynchronize());
    size_t csz; CK(cudaMemcpy(&csz, (void *)dsz, 8, cudaMemcpyDeviceToHost)); CUdeviceptr gas; CK(cudaMalloc((void **)&gas, csz)); OX(optixAccelCompact(ctx, 0, h0, gas, csz, &h)); CK(cudaDeviceSynchronize());
    OptixModuleCompileOptions mo{}; OptixPipelineCompileOptions po{}; po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS; po.numPayloadValues = 1; po.numAttributeValues = 2;
    po.pipelineLaunchParamsVariableName = "params"; po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    std::vector<char> ptx = slurp(argv[1]); OptixModule m; ls = sizeof log; OX(optixModuleCreate(ctx, &mo, &po, ptx.data(), ptx.size(), log, &ls, &m));
    OptixProgramGroupOptions go{}; OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = m; d[1].miss.entryFunctionName = "__miss__ms";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__ch";
    OptixProgramGroup pg[3]; ls = sizeof log; OX(optixProgramGroupCreate(ctx, d, 3, &go, log, &ls, pg));
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; OptixPipeline pipe; ls = sizeof log; OX(optixPipelineCreate(ctx, &po, &lo, pg, 3, log, &ls, &pipe));
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) S { char h[OPTIX_SBT_RECORD_HEADER_SIZE]; } rec[3]; for (int k = 0; k < 3; ++k) OX(optixSbtRecordPackHeader(pg[k], &rec[k]));
    CUdeviceptr drec; CK(cudaMalloc((void **)&drec, sizeof rec)); CK(cudaMemcpy((void *)drec, rec, sizeof rec, cudaMemcpyHostToDevice));
    OptixShaderBindingTable sbt{}; sbt.raygenRecord = drec; sbt.missRecordBase = drec + sizeof(S); sbt.missRecordStrideInBytes = sizeof(S); sbt.missRecordCount = 1; sbt.hitgroupRecordBase = drec + 2 * sizeof(S); sbt.hitgroupRecordStrideInBytes = sizeof(S); sbt.hitgroupRecordCount = 1;
    const unsigned W = atoi(argv[5]), H = atoi(argv[6]); const size_t n = (size_t)W * H;
    Params p{}; p.rays = (const Ray8 *)dr; p.nrays = rays.size() / 32; p.handle = h; p.width = W; CK(cudaMalloc((void **)&p.rec, n * sizeof(Rec))); CK(cudaMemset(p.rec, 0xff, n * sizeof(Rec)));
    CUdeviceptr dp; CK(cudaMalloc((void **)&dp, sizeof p)); CK(cudaMemcpy((void *)dp, &p, sizeof p, cudaMemcpyHostToDevice));
    for (int k = 0; k < 2; ++k) { OX(optixLaunch(pipe, 0, dp, sizeof p, &sbt, W, H, 1)); CK(cudaDeviceSynchronize()); }
    std::vector<Rec> o(n); CK(cudaMemcpy(o.data(), p.rec, n * sizeof(Rec), cudaMemcpyDeviceToHost));
    FILE *f = fopen(argv[4], "wbx"); if (!f) { fprintf(stderr, "refusing to overwrite %s\n", argv[4]); return 2; } fwrite(o.data(), sizeof(Rec), n, f); fclose(f);
    printf("probe done %u x %u\n", W, H); return 0;
}

// Occ_1 host (OptiX only, no TTU code): build one GAS (tri soup or custom boxes) with given flags, time optixLaunch for several ray kinds, write per ray results to a raw file (mode x).
//   oxtime tri|aabb PTX IN.bin FLAGS OUTDIR TAG REPS     writes OUTDIR/TAG_<kind>.bin and prints one json line per launch kind
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "oxparams.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
int main(int argc, char **argv)
{
    if (argc < 8) return 2;
    const bool tri = !strcmp(argv[1], "tri"); const unsigned flags = (unsigned)atoi(argv[4]) | OPTIX_BUILD_FLAG_ALLOW_COMPACTION; const int reps = atoi(argv[7]);
    std::ifstream pf(argv[2]); std::stringstream ss; ss << pf.rdbuf(); std::string ptx = ss.str();
    FILE *f = fopen(argv[3], "rb"); if (!f) return 2; fseek(f, 0, SEEK_END); size_t nb = ftell(f); fseek(f, 0, SEEK_SET); std::vector<float> v(nb / 4); if (fread(v.data(), 4, v.size(), f) != v.size()) return 2; fclose(f);
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr db; CK(cudaMalloc((void **)&db, nb)); CK(cudaMemcpy((void *)db, v.data(), nb, cudaMemcpyHostToDevice));
    unsigned fl = tri ? OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT : OPTIX_GEOMETRY_FLAG_NONE; OptixBuildInput bi{};
    if (tri) { bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.numVertices = (unsigned)(v.size() / 3); bi.triangleArray.vertexBuffers = &db; bi.triangleArray.flags = &fl; bi.triangleArray.numSbtRecords = 1; }
    else { bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES; bi.customPrimitiveArray.aabbBuffers = &db; bi.customPrimitiveArray.numPrimitives = (unsigned)(v.size() / 6); bi.customPrimitiveArray.strideInBytes = 24; bi.customPrimitiveArray.flags = &fl; bi.customPrimitiveArray.numSbtRecords = 1; }
    OptixAccelBuildOptions ao{}; ao.buildFlags = flags; ao.operation = OPTIX_BUILD_OPERATION_BUILD; OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, out, em; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void **)&out, bs.outputSizeInBytes)); CK(cudaMalloc((void **)&em, 8));
    OptixAccelEmitDesc ed{}; ed.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; ed.result = em; OptixTraversableHandle h;
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, out, bs.outputSizeInBytes, &h, &ed, 1)); CK(cudaDeviceSynchronize());
    size_t cs = 0; CK(cudaMemcpy(&cs, (void *)em, 8, cudaMemcpyDeviceToHost)); CUdeviceptr o2; CK(cudaMalloc((void **)&o2, cs)); OptixTraversableHandle root; OX(optixAccelCompact(ctx, 0, h, o2, cs, &root)); CK(cudaDeviceSynchronize());
    OptixModuleCompileOptions mo{}; OptixPipelineCompileOptions po{};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS; po.numPayloadValues = 2; po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = tri ? OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE : OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
    char log[4096]; size_t ls = sizeof log; OptixModule m; OX(optixModuleCreate(ctx, &mo, &po, ptx.c_str(), ptx.size(), log, &ls, &m));
    OptixProgramGroupOptions go{}; OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = m; d[1].miss.entryFunctionName = "__miss__ms";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    if (tri) { d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__ch"; }
    else { d[2].hitgroup.moduleIS = m; d[2].hitgroup.entryFunctionNameIS = "__intersection__is"; d[2].hitgroup.moduleAH = m; d[2].hitgroup.entryFunctionNameAH = "__anyhit__ah"; }
    OptixProgramGroup pg[3]; ls = sizeof log; OX(optixProgramGroupCreate(ctx, d, 3, &go, log, &ls, pg));
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; OptixPipeline pipe; ls = sizeof log; OX(optixPipelineCreate(ctx, &po, &lo, pg, 3, log, &ls, &pipe));
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Rec { char h[OPTIX_SBT_RECORD_HEADER_SIZE]; };
    Rec rec[3]; for (int k = 0; k < 3; ++k) OX(optixSbtRecordPackHeader(pg[k], &rec[k]));
    CUdeviceptr drec; CK(cudaMalloc((void **)&drec, sizeof rec)); CK(cudaMemcpy((void *)drec, rec, sizeof rec, cudaMemcpyHostToDevice));
    OptixShaderBindingTable sbt{}; sbt.raygenRecord = drec; sbt.missRecordBase = drec + sizeof(Rec); sbt.missRecordStrideInBytes = sizeof(Rec); sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = drec + 2 * sizeof(Rec); sbt.hitgroupRecordStrideInBytes = sizeof(Rec); sbt.hitgroupRecordCount = 1;
    // launch kinds, smallest first
    struct K { const char *name; unsigned kind, n; }; std::vector<K> ks;
    if (tri) ks = {{"miss1k", 0, 1024}, {"cam1k", 1, 1024}, {"cam", 1, 1008u * 1008u}, {"rnd", 2, 1017856}};
    else ks = {{"pts", 3, 262144}, {"ptsx", 4, 262144}};
    std::vector<float3> pts; CUdeviceptr dp = 0;
    if (!tri) { for (size_t i = 0; i + 5 < v.size(); i += 6) pts.push_back({0.5f * (v[i] + v[i + 3]), 0.5f * (v[i + 1] + v[i + 4]), 0.5f * (v[i + 2] + v[i + 5])}); CK(cudaMalloc((void **)&dp, pts.size() * 12)); CK(cudaMemcpy((void *)dp, pts.data(), pts.size() * 12, cudaMemcpyHostToDevice)); }
    for (const K &k : ks) {
        unsigned n = k.n; if (!tri && n > pts.size()) n = (unsigned)pts.size();
        CUdeviceptr dout; CK(cudaMalloc((void **)&dout, (size_t)n * 8)); CK(cudaMemset((void *)dout, 0, (size_t)n * 8));
        Params prm{}; prm.handle = root; prm.n = n; prm.kind = k.kind; prm.W = 1008; prm.out = (uint2 *)dout; prm.pts = (const float3 *)dp; prm.boxes = (const float *)db;
        CUdeviceptr dprm; CK(cudaMalloc((void **)&dprm, sizeof prm)); CK(cudaMemcpy((void *)dprm, &prm, sizeof prm, cudaMemcpyHostToDevice));
        OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, n, 1, 1)); CK(cudaDeviceSynchronize());   // warm up
        std::vector<float> ms; cudaEvent_t a0, a1; CK(cudaEventCreate(&a0)); CK(cudaEventCreate(&a1));
        for (int r = 0; r < reps; ++r) { CK(cudaEventRecord(a0)); OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, n, 1, 1)); CK(cudaEventRecord(a1)); CK(cudaEventSynchronize(a1)); float t; CK(cudaEventElapsedTime(&t, a0, a1)); ms.push_back(t); }
        std::vector<uint2> res(n); CK(cudaMemcpy(res.data(), (void *)dout, (size_t)n * 8, cudaMemcpyDeviceToHost));
        std::string path = std::string(argv[5]) + "/" + argv[6] + "_" + k.name + ".bin"; FILE *rf = fopen(path.c_str(), "wbx"); if (!rf) { fprintf(stderr, "refuse: %s exists\n", path.c_str()); return 2; } fwrite(res.data(), 8, n, rf); fclose(rf);
        size_t hits = 0, cand = 0; for (auto &r : res) { if (k.kind >= 3) cand += r.x; else if (r.x != 0xffffffffu) ++hits; }
        std::sort(ms.begin(), ms.end());
        printf("{\"tag\": \"%s\", \"kind\": \"%s\", \"n\": %u, \"reps\": %d, \"ms_median\": %.5f, \"ms_min\": %.5f, \"hits\": %zu, \"candidates\": %zu, \"gas_bytes\": %zu}\n", argv[6], k.name, n, reps, ms[ms.size() / 2], ms[0], hits, cand, cs);
        CK(cudaFree((void *)dout)); CK(cudaFree((void *)dprm));
    }
    return 0;
}

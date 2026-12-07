// BVH_7 host (OptiX only, no TTU code, no launch): builds a triangle GAS in this process, optional compaction, copies our own buffer out with cudaMemcpy.
//   bvhdump TRIS.bin OUT.gas [compact]      TRIS.bin = 9 floats per triangle (non indexed vertices)
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    bool compact = argc > 3 && !strcmp(argv[3], "compact");
    FILE *f = fopen(argv[1], "rb"); if (!f) return 2; std::vector<float> v; float x; while (fread(&x, 4, 1, f) == 1) v.push_back(x); fclose(f);
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr dv; CK(cudaMalloc((void **)&dv, v.size() * 4)); CK(cudaMemcpy((void *)dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    // env GEOS=k: split the triangles over k build inputs (k SBT records); GEOFLAG: geometry flags (0 none, 1 disable anyhit, 2 once, 4 no culling)
    const int K = getenv("GEOS") ? atoi(getenv("GEOS")) : 1; unsigned fl = getenv("GEOFLAG") ? (unsigned)strtoul(getenv("GEOFLAG"), 0, 0) : OPTIX_GEOMETRY_FLAG_NONE;
    const unsigned nv = (unsigned)(v.size() / 3), ntri = nv / 3; std::vector<OptixBuildInput> bis(K); std::vector<CUdeviceptr> dvs(K);
    for (int k = 0; k < K; ++k) {
        unsigned t0 = ntri * k / K, t1 = ntri * (k + 1) / K; dvs[k] = dv + (CUdeviceptr)t0 * 36;
        OptixBuildInput &bi = bis[k]; bi = {}; bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.numVertices = (t1 - t0) * 3; bi.triangleArray.vertexBuffers = &dvs[k]; bi.triangleArray.flags = &fl; bi.triangleArray.numSbtRecords = 1;
    }
    OptixAccelBuildOptions ao{}; ao.buildFlags = compact ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : OPTIX_BUILD_FLAG_NONE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, bis.data(), K, &bs));
    CUdeviceptr tmp, out, em; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void **)&out, bs.outputSizeInBytes)); CK(cudaMalloc((void **)&em, 8));
    OptixAccelEmitDesc ed{}; ed.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; ed.result = em;
    OptixTraversableHandle h; OX(optixAccelBuild(ctx, 0, &ao, bis.data(), K, tmp, bs.tempSizeInBytes, out, bs.outputSizeInBytes, &h, compact ? &ed : nullptr, compact ? 1 : 0)); CK(cudaDeviceSynchronize());
    size_t sz = bs.outputSizeInBytes; CUdeviceptr src = out;
    if (compact) {
        size_t cs = 0; CK(cudaMemcpy(&cs, (void *)em, 8, cudaMemcpyDeviceToHost)); CUdeviceptr o2; CK(cudaMalloc((void **)&o2, cs));
        OptixTraversableHandle h2; OX(optixAccelCompact(ctx, 0, h, o2, cs, &h2)); CK(cudaDeviceSynchronize()); src = o2; sz = cs;
    }
    std::vector<char> b(sz); CK(cudaMemcpy(b.data(), (void *)src, sz, cudaMemcpyDeviceToHost));
    f = fopen(argv[2], "wbx"); if (!f) { fprintf(stderr, "refuse: exists\n"); return 2; } fwrite(b.data(), 1, sz, f); fclose(f);
    printf("size %zu%s\n", sz, compact ? " compacted" : ""); return 0;
}

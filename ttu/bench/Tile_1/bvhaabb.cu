// Tile_1 host (OptiX only, no TTU code): custom primitive GAS of axis aligned boxes (6 floats per box: lo xyz, hi xyz), compacted, copied out with cudaMemcpy.  bvhaabb BOXES.bin OUT.gas
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d %d\n", __FILE__, __LINE__, (int)r_); exit(2); } } while (0)
int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    FILE *f = fopen(argv[1], "rb"); if (!f) return 2; fseek(f, 0, SEEK_END); size_t n = ftell(f) / 24; fseek(f, 0, SEEK_SET); std::vector<float> v(n * 6); if (fread(v.data(), 4, v.size(), f) != v.size()) return 2; fclose(f);
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr db; CK(cudaMalloc((void **)&db, v.size() * 4)); CK(cudaMemcpy((void *)db, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    unsigned fl = OPTIX_GEOMETRY_FLAG_NONE; OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers = &db; bi.customPrimitiveArray.numPrimitives = (unsigned)n; bi.customPrimitiveArray.strideInBytes = 24; bi.customPrimitiveArray.flags = &fl; bi.customPrimitiveArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, out, em; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void **)&out, bs.outputSizeInBytes)); CK(cudaMalloc((void **)&em, 8));
    OptixAccelEmitDesc ed{}; ed.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; ed.result = em; OptixTraversableHandle h;
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, out, bs.outputSizeInBytes, &h, &ed, 1)); CK(cudaDeviceSynchronize());
    size_t cs = 0; CK(cudaMemcpy(&cs, (void *)em, 8, cudaMemcpyDeviceToHost)); CUdeviceptr o2; CK(cudaMalloc((void **)&o2, cs)); OptixTraversableHandle h2; OX(optixAccelCompact(ctx, 0, h, o2, cs, &h2)); CK(cudaDeviceSynchronize());
    std::vector<char> b(cs); CK(cudaMemcpy(b.data(), (void *)o2, cs, cudaMemcpyDeviceToHost));
    f = fopen(argv[2], "wbx"); if (!f) { fprintf(stderr, "refuse: exists\n"); return 2; } fwrite(b.data(), 1, cs, f); fclose(f); printf("boxes %zu uncompacted %zu compacted %zu\n", n, (size_t)bs.outputSizeInBytes, cs); return 0;
}

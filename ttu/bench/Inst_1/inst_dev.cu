// Instance level cost (2026-12-04): OptiX only. Each thread traces `traces` rays one after the other; each ray's origin depends on the previous result.
#include <optix.h>
#include "inst.h"
extern "C" { __constant__ Params params; }
static __forceinline__ __device__ unsigned long long clk() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
extern "C" __global__ void __raygen__rg() {
    const unsigned i = optixGetLaunchIndex().x;
    // a small jitter around the target: hit (0.30, 0.30) inside the triangle, miss (0.70, 0.70) outside it but inside its box
    const float c = params.miss ? 0.70f : 0.30f;
    const float cx = params.miss == 2 ? 0.80f : c, cy = params.miss == 2 ? 0.15f : c;   // 2 = transform control: inside the triangle as built, outside it after 8 rotations of 3 degrees
    const float x = cx + 0.02f * (((i * 2654435761u) >> 20) / 4096.0f - 0.5f), y = cy + 0.02f * (((i * 40503u + 12345u) & 4095u) / 4096.0f - 0.5f);
    unsigned hits = 0; float tsum = 0.0f, dep = 0.0f;
    const unsigned long long t0 = params.clocked ? clk() : 0ull;
    for (int k = 0; k < params.traces; ++k) {
        unsigned p0 = 0u;
        optixTrace(params.handle, make_float3(x + dep * 1e-30f, y, -1.0f), make_float3(0.0f, 0.0f, 1.0f), 0.0f, 10.0f, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0);
        dep = __uint_as_float(p0);
        if (p0) { ++hits; tsum += dep; }
    }
    if (params.clocked) params.cyc[i] = clk() - t0;
    params.hits[i] = hits; params.tsum[i] = tsum;
}
extern "C" __global__ void __closesthit__ch() { optixSetPayload_0(__float_as_uint(optixGetRayTmax())); }
extern "C" __global__ void __miss__ms() { optixSetPayload_0(0u); }

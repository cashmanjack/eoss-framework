// Occ_1 OptiX programs (model/predictions_fastbuild_speed.md)
#include <optix.h>
#include "oxparams.h"
extern "C" __constant__ Params params;
__device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__device__ __forceinline__ float u01(unsigned h) { return (float)(h >> 8) * (1.0f / 16777216.0f); }
extern "C" __global__ void __raygen__rg()
{
    const unsigned i = optixGetLaunchIndex().x; if (i >= params.n) return;
    float3 o, d; float tmax = 1e16f;
    if (params.kind == 0) { o = make_float3(5.f, 5.f, -5.f + 1e-3f * (i & 7)); d = make_float3(0.f, 0.f, -1.f); }
    else if (params.kind == 1) {
        const unsigned ix = i % params.W, iy = i / params.W; o = make_float3(0.5f, 0.5f, -1.5f);
        float3 v = make_float3(((ix + 0.5f) / params.W) - 0.5f, ((iy + 0.5f) / params.W) - 0.5f, 1.5f); const float l = rsqrtf(v.x * v.x + v.y * v.y + v.z * v.z); d = make_float3(v.x * l, v.y * l, v.z * l);
    } else if (params.kind == 2) {
        const unsigned h0 = hash32(i * 4u + 1u), h1 = hash32(i * 4u + 2u), h2 = hash32(i * 4u + 3u), h3 = hash32(i * 4u + 4u);
        o = make_float3(u01(h0), u01(h1), u01(h2));
        float3 v = make_float3(u01(h3) * 2.f - 1.f, u01(hash32(h3)) * 2.f - 1.f, u01(hash32(h3 + 7u)) * 2.f - 1.f); const float l = rsqrtf(v.x * v.x + v.y * v.y + v.z * v.z + 1e-12f); d = make_float3(v.x * l, v.y * l, v.z * l);
    } else { o = params.pts[i]; d = make_float3(1.f, 0.f, 0.f); tmax = 1e-20f; }   // kinds 3 and 4
    unsigned p0 = 0xffffffffu, p1 = 0xffffffffu; if (params.kind >= 3) { p0 = 0; p1 = 0; }
    optixTrace(params.handle, o, d, 0.f, tmax, 0.f, OptixVisibilityMask(255), params.kind >= 3 ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0, p1);
    params.out[i] = make_uint2(p0, p1);
}
extern "C" __global__ void __miss__ms() {}
extern "C" __global__ void __closesthit__ch() { optixSetPayload_0(__float_as_uint(optixGetRayTmax())); optixSetPayload_1(optixGetPrimitiveIndex()); }
extern "C" __global__ void __intersection__is()
{
    if (params.kind == 4) { const float *b = params.boxes + 6ull * optixGetPrimitiveIndex(); const float3 o = optixGetWorldRayOrigin(); if (!(o.x >= b[0] && o.x <= b[3] && o.y >= b[1] && o.y <= b[4] && o.z >= b[2] && o.z <= b[5])) return; }
    optixReportIntersection(0.f, 0);
}
extern "C" __global__ void __anyhit__ah() { optixSetPayload_0(optixGetPayload_0() + 1u); optixIgnoreIntersection(); }

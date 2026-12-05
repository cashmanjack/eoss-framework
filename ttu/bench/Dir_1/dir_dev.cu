// Which boxes a zero length ray is offered, per direction (2026-12-04). OptiX only. The intersection program records; it reports no hit, so traversal offers everything.
#include <optix.h>
#include "dir.h"
extern "C" { __constant__ Params params; }
static __forceinline__ __device__ unsigned long long mix(unsigned v) {   // order independent set hash term
    unsigned long long x = (unsigned long long)(v + 1u) * 0xff51afd7ed558ccdull; x ^= x >> 31; x *= 0xc4ceb9fe1a85ec53ull; return x ^ (x >> 29);
}
extern "C" __global__ void __raygen__rg() {
    const unsigned i = optixGetLaunchIndex().x, q = params.first + i;
    const float4 p = params.pts[q * params.stride];
    float3 d = make_float3(params.dir == 0, params.dir == 1, params.dir == 2);
    if (params.dir == 3) {
        const unsigned long long h = mix(q ^ 0x5a5a5a5au);
        const float z = ((h & 0xfffff) / 524288.0f) - 1.0f, a = ((h >> 20) & 0xfffff) * (6.2831853f / 1048576.0f), s = sqrtf(fmaxf(0.0f, 1.0f - z * z));
        d = make_float3(s * cosf(a), s * sinf(a), z);
    }
    Out o = {}; List &l = params.list[i]; l.n = 0;
    params.out[i] = o;
    optixTrace(params.handle, make_float3(p.x, p.y, p.z), d, 0.0f, 1e-16f, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
    // k lists as a mapping without a distance recheck would keep them (nearest first)
    Out &r = params.out[i];
    const int ks[2] = {5, 50};
    for (int j = 0; j < 2; ++j) {
        const unsigned m = l.n < (unsigned)ks[j] ? l.n : ks[j];
        r.nk[j] = m; r.hk[j] = 0;
        for (unsigned t = 0; t < m; ++t) r.hk[j] += mix(l.id[t]);
    }
}
extern "C" __global__ void __intersection__is() {
    const unsigned i = optixGetLaunchIndex().x, prim = optixGetPrimitiveIndex(), self = (params.first + i) * params.stride;
    const float4 c = params.pts[prim]; const float3 o = optixGetWorldRayOrigin(); const float r = params.r;
    const float dx = o.x - c.x, dy = o.y - c.y, dz = o.z - c.z, d2 = dx * dx + dy * dy + dz * dz;
    const bool in = o.x >= c.x - r && o.x <= c.x + r && o.y >= c.y - r && o.y <= c.y + r && o.z >= c.z - r && o.z <= c.z + r;
    Out &out = params.out[i]; const unsigned long long h = mix(prim);
    out.n[0]++; out.h[0] += h;
    if (in) { out.n[1]++; out.h[1] += h; }
    if (d2 < r * r) { out.n[2]++; out.h[2] += h; }
    if (prim == self) return;
    List &l = params.list[i];
    unsigned n = l.n;
    auto before = [&](float d, unsigned id) { return d2 < d || (d2 == d && prim < id); };
    if (n == KN && !before(l.d[KN - 1], l.id[KN - 1])) return;
    unsigned t = n < KN ? n : KN - 1;
    while (t > 0 && before(l.d[t - 1], l.id[t - 1])) { l.d[t] = l.d[t - 1]; l.id[t] = l.id[t - 1]; --t; }
    l.d[t] = d2; l.id[t] = prim;
    if (n < KN) l.n = n + 1;
}
extern "C" __global__ void __miss__ms() {}

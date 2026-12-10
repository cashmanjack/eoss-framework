// OxGap_1 probe (OptiX only, no traversal unit code of ours): every launch index records which SM, warp slot, lane and block ran it, and the SM clock before and after its trace.
#include <optix.h>
#include "probe.h"
extern "C" __constant__ Params params;
#define SREG(name, reg) unsigned name; asm volatile("mov.u32 %0, " reg ";" : "=r"(name))
extern "C" __global__ void __raygen__rg()
{
    const uint3 li = optixGetLaunchIndex(); const unsigned long long i = (unsigned long long)li.y * params.width + li.x;
    SREG(sm, "%%smid"); SREG(wp, "%%warpid"); SREG(ln, "%%laneid"); SREG(cx, "%%ctaid.x"); SREG(cy, "%%ctaid.y"); SREG(cz, "%%ctaid.z"); SREG(tx, "%%tid.x"); SREG(ty, "%%tid.y"); SREG(tz, "%%tid.z");
    unsigned long long t0, t1; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
    unsigned hit = 0;
    const Ray8 r = params.rays[i % params.nrays];
    optixTrace(params.handle, make_float3(r.o[0], r.o[1], r.o[2]), make_float3(r.d[0], r.d[1], r.d[2]), r.tmin, r.tmax, 0.f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, hit);
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));
    Rec x; x.sm = sm; x.warp = wp; x.lane = ln; x.cta[0] = cx; x.cta[1] = cy; x.cta[2] = cz; x.tid[0] = tx; x.tid[1] = ty; x.tid[2] = tz; x.hit = hit; x.t0 = t0; x.t1 = t1;
    params.rec[i] = x;
}
extern "C" __global__ void __miss__ms() { optixSetPayload_0(0u); }
extern "C" __global__ void __closesthit__ch() { optixSetPayload_0(1u); }

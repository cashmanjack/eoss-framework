#pragma once
#include <optix_types.h>
struct Ray8 { float o[3], tmin, d[3], tmax; };
struct Rec { unsigned sm, warp, lane, cta[3], tid[3], hit; unsigned long long t0, t1; };
struct Params { const Ray8 *rays; unsigned long long nrays; Rec *rec; OptixTraversableHandle handle; unsigned width; };

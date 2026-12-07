#pragma once
#include <optix_types.h>
struct Params {
    OptixTraversableHandle handle;
    unsigned n, kind, W;     // kind 0 miss, 1 camera, 2 random, 3 point queries (custom boxes)
    uint2 *out;              // per ray: (float bits of t or 0xffffffff for a miss, primitive id); kind 3: (candidate count, 0)
    const float3 *pts; const float *boxes;   // kind 4: like 3, but the intersection program tests the stored box exactly       // kind 3: query points
};

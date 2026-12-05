#pragma once
#include <optix.h>
struct Out { unsigned n[3]; unsigned pad; unsigned long long h[3]; };  // 0 offered, 1 inside the primitive's box, 2 within r
struct Params { OptixTraversableHandle handle; const float4 *pts; Out *out; float r; unsigned first, stride; int dir; };

#pragma once
#include <optix.h>
#define KN 50
struct Out { unsigned n[3]; unsigned pad; unsigned long long h[3]; unsigned nk[2]; unsigned long long hk[2]; };  // 0 offered, 1 inside the primitive's box, 2 within r; k = 5 and 50 lists
struct List { float d[KN]; unsigned id[KN]; unsigned n; };
struct Params { OptixTraversableHandle handle; const float4 *pts; Out *out; List *list; float r; unsigned first, stride; int dir; };

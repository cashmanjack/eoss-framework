#pragma once
#include <optix.h>
struct Params { OptixTraversableHandle handle; unsigned long long *cyc; unsigned *hits; float *tsum; int traces, miss, clocked; };

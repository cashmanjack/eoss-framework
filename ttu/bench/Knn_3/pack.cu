// The host path change our kNN has (ttu/rehost/rtnn_e2e.h, e2e_pack), for the two OptiX programs: after a launch, one status word per active query (bit 0 done; the
// raygen program has already applied the stop rule to counts) and the lists of finished queries kept on the GPU at their query index. heap is per launch slot.
__global__ void pack_lists(const unsigned *counts, const unsigned *heap, const int *active, unsigned *status, unsigned *res, int na, int two_k, unsigned k, int keep_all)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na) return;
    const bool done = counts[i] >= k;
    status[i] = done ? 1u : 0u;
    if (done || keep_all) { const unsigned *o = heap + (size_t)i * two_k; unsigned *d = res + (size_t)active[i] * two_k; for (int w = 0; w < two_k; ++w) d[w] = o[w]; }
}

// rays of a round, built on the GPU from the queries and the active ids (the same bytes the host loop wrote: query xyz, current radius)
__global__ void gather_rays(const float4 *queries, const int *active, float4 *rays, float radius, int na)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) { const float4 q = queries[active[i]]; rays[i] = make_float4(q.x, q.y, q.z, radius); }
}

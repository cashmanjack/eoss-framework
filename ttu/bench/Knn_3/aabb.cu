__global__ void compute_aabbs(const float4* geom, float* aabbs, float radius, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) { float4 p = geom[idx];
        aabbs[idx * 6 + 0] = p.x - radius; aabbs[idx * 6 + 1] = p.y - radius; aabbs[idx * 6 + 2] = p.z - radius;
        aabbs[idx * 6 + 3] = p.x + radius; aabbs[idx * 6 + 4] = p.y + radius; aabbs[idx * 6 + 5] = p.z + radius; } }

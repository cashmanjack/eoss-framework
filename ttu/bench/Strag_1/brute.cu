// Our straggler finisher: exact K nearest neighbors (self excluded by index) of a few queries over all points, in CUDA.
// scan: one thread per (query, slice); thread s looks at points s, s + S, s + 2S, ... and keeps its K smallest.
// merge: one thread merges up to 16 sorted lists of one query into one; repeated until one list per query remains.
#include <cuda_runtime.h>
#include <vector>
#include "brute.h"
#define KMAX 64
#define FAN 16
struct BE { float d2; int ind; };

__global__ void scan_k(const float3 *P, int n, const int *ids, int nq, int S, int k, BE *out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nq * S) return;
  const int q = ids[t / S];
  const float3 c = P[q];
  float d[KMAX]; int id[KMAX];
  for (int j = 0; j < k; ++j) { d[j] = 3.4e38f; id[j] = -1; }
  for (int i = t % S; i < n; i += S) {
    const float3 p = P[i];
    const float x = p.x - c.x, y = p.y - c.y, z = p.z - c.z, v = x * x + y * y + z * z;
    if (v >= d[k - 1] || i == q) continue;
    int j = k - 1;
    for (; j > 0 && d[j - 1] > v; --j) { d[j] = d[j - 1]; id[j] = id[j - 1]; }
    d[j] = v; id[j] = i;
  }
  for (int j = 0; j < k; ++j) out[(size_t)t * k + j] = BE{d[j], id[j]};
}

__global__ void merge_k(const BE *in, int nq, int S, int S2, int k, BE *out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nq * S2) return;
  const int q = t / S2, g = t % S2, first = g * FAN, m = min(FAN, S - first);
  int head[FAN];
  for (int l = 0; l < FAN; ++l) head[l] = 0;
  for (int j = 0; j < k; ++j) {
    BE best{3.4e38f, -1}; int bl = 0;
    for (int l = 0; l < m; ++l) {
      if (head[l] >= k) continue;
      const BE e = in[((size_t)q * S + first + l) * k + head[l]];
      if (e.ind >= 0 && (best.ind < 0 || e.d2 < best.d2)) { best = e; bl = l; }
    }
    if (best.ind >= 0) head[bl]++;
    out[(size_t)t * k + j] = best;
  }
}

#define BC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return (int)e_; } while (0)

int brute_knn(const float *xyz, int n, const std::vector<int> &q, int k, std::vector<int> &ind, std::vector<float> &d2) {
  const int nq = (int)q.size();
  if (k > KMAX || nq < 1) return -1;
  int S = 65536 / nq; if (S < 64) S = 64; if (S > 16384) S = 16384;
  float3 *P; int *ids; BE *a, *b;
  BC(cudaMalloc(&P, (size_t)n * 12)); BC(cudaMalloc(&ids, nq * 4));
  BC(cudaMalloc(&a, (size_t)nq * S * k * sizeof(BE))); BC(cudaMalloc(&b, (size_t)nq * ((S + FAN - 1) / FAN) * k * sizeof(BE)));
  BC(cudaMemcpy(P, xyz, (size_t)n * 12, cudaMemcpyHostToDevice)); BC(cudaMemcpy(ids, q.data(), nq * 4, cudaMemcpyHostToDevice));
  scan_k<<<((size_t)nq * S + 255) / 256, 256>>>(P, n, ids, nq, S, k, a); BC(cudaGetLastError());
  BE *src = a, *dst = b;
  while (S > 1) {
    const int S2 = (S + FAN - 1) / FAN;
    merge_k<<<((size_t)nq * S2 + 255) / 256, 256>>>(src, nq, S, S2, k, dst); BC(cudaGetLastError());
    S = S2; BE *tmp = src; src = dst; dst = tmp;
  }
  std::vector<BE> h((size_t)nq * k);
  BC(cudaMemcpy(h.data(), src, h.size() * sizeof(BE), cudaMemcpyDeviceToHost));
  ind.resize(h.size()); d2.resize(h.size());
  for (size_t i = 0; i < h.size(); ++i) { ind[i] = h[i].ind; d2[i] = h[i].d2; }
  BC(cudaFree(P)); BC(cudaFree(ids)); BC(cudaFree(a)); BC(cudaFree(b));
  return 0;
}

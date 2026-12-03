"""Model v2, RTNN knn search launch (frozen 2026-12-03, model/FROZEN.md; text in model/diag/FORM_v2.md). Do not edit: any change is v3.
T = max(T_thr, T_chain) + T_buf, milliseconds.
 T_thr = (110 + 4.9 q_mean) N / (SM x CLK); q = 1.10 C + 1 per query; no early stop. T_chain = largest q x 575 / CLK. T_buf = 3.7 microseconds per MB (1e6 bytes) of the N x K x 4 byte output buffer.
 N = rows the program reads (points = queries). C = per query count of points in the Chebyshev ball of radius r (self included) among the points the program ACTUALLY built."""
import numpy as np
CLK, L_RT = 2.5e9, 575.0
def predict(N, K, C, SM=142):
    q = 1.10 * np.asarray(C, float) + 1
    thr = (110 + 4.9 * q.mean()) * N / (SM * CLK) * 1e3
    chain = q.max() * L_RT / CLK * 1e3
    buf = 3.7e-3 * N * K * 4 / 1e6
    return dict(ms=float(max(thr, chain) + buf), thr_ms=float(thr), chain_ms=float(chain), buf_ms=float(buf), mean_C=float(np.mean(C)))

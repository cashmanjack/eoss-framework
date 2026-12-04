"""Model v3, RTNN knn search launch (frozen 2026-12-04, model/FROZEN.md; text in model/v3/FORM_v3.md). Do not edit: any change is v4.
Inputs per cell from model/v3/counts.py: rows N, per query means n (nodes), l (leaf slots), q (primitives in those slots), and nl_max = largest n + l over the sampled queries."""
CLK, L_NODE, C_NODE, A0, A1 = 2.5e9, 301.0, 5.5, 6.2123, 0.05840
def predict(N, K, n_mean, l_mean, q_mean, nl_max, SM=142):
    thr = N * (C_NODE * (n_mean + l_mean) + (A0 + A1 * K) * q_mean) / (SM * CLK) * 1e3
    chain = nl_max * L_NODE / CLK * 1e3
    buf = 3.7e-3 * N * K * 4 / 1e6
    return dict(ms=float(max(thr, chain) + buf), thr_ms=float(thr), chain_ms=float(chain), buf_ms=float(buf))

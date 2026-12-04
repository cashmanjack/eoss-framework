"""Per launch kernel choice (rule fixed in model/predictions_adapt.md before any run): sample 1,024 queries evenly over the launch's queries, count the points within r of
each (CPU grid, self included), S = p99 / max(median, 1); S >= 3 picks the four candidates per iteration build (--quad), else the one candidate build."""
import time
import numpy as np

THRESHOLD, SAMPLE = 3.0, 1024


def counts(P, Q, r):
    """Points within r of each query in Q (float32 arithmetic, the kernel's distance expression up to fma), through a grid of cell size r."""
    P = np.asarray(P, np.float32); Q = np.asarray(Q, np.float32); r = np.float32(r); r2 = r * r
    lo = P.min(0); cell = np.floor((P - lo) / r).astype(np.int64); dim = cell.max(0) + 3
    key = lambda c: (c[..., 0] * dim[1] + c[..., 1]) * dim[2] + c[..., 2]
    k = key(cell); order = np.argsort(k, kind='stable'); k = k[order]; S = P[order]
    off = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    out = np.zeros(len(Q), np.int64)
    qc = np.floor((Q - lo) / r).astype(np.int64)
    for i, q in enumerate(Q):
        n = qc[i] + off; n = n[((n >= 0) & (n < dim)).all(1)]
        want = key(n); a = np.searchsorted(k, want, 'left'); b = np.searchsorted(k, want, 'right')
        for s, e in zip(a, b):
            if e > s:
                d = S[s:e] - q
                out[i] += int(np.count_nonzero((d * d).sum(1) <= r2))
    return out


def choose(P, Q, r):
    t = time.time()
    n = counts(P, Q[(np.arange(SAMPLE) * len(Q)) // SAMPLE], r)
    p50, p99 = float(np.median(n)), float(np.percentile(n, 99))
    s = p99 / max(p50, 1.0)
    return dict(build='quad' if s >= THRESHOLD else 'sched', S=s, p50=p50, p99=p99, mean=float(n.mean()), estimate_s=time.time() - t)

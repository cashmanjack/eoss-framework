"""probe_sum.py OUT.bin W H: how a launch maps indices to warps and lanes. A hardware warp is identified by (SM, warp slot, identical entry clock) of the real %smid, %warpid, %clock64
(OptiX virtualizes %tid and %ctaid: they read back the launch index, so they are not used)."""
import sys
import numpy as np
f, W, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = np.dtype([('sm', 'u4'), ('warp', 'u4'), ('lane', 'u4'), ('cta', 'u4', 3), ('tid', 'u4', 3), ('hit', 'u4'), ('t0', 'u8'), ('t1', 'u8')])
r = np.fromfile(f, d); n = W * H; assert len(r) == n and (r['sm'] != 0xffffffff).all()
x, y = np.arange(n) % W, np.arange(n) // W
o = np.lexsort((r['lane'], r['t0'], r['warp'], r['sm']))
new = np.r_[True, (np.diff(r['sm'][o].astype(np.int64)) != 0) | (np.diff(r['warp'][o].astype(np.int64)) != 0) | (np.diff(r['t0'][o].astype(np.int64)) != 0)]
st = np.flatnonzero(new); sz = np.diff(np.r_[st, n]); gid = np.cumsum(new) - 1
print('W %d H %d | SMs %d | warp slot ids %d..%d | warps %d, sizes %s' % (W, H, len(np.unique(r['sm'])), r['warp'].min(), r['warp'].max(), len(st), {int(k): int(v) for k, v in zip(*np.unique(sz, return_counts=True))}))
full = st[sz == 32]
I = o[full[:, None] + np.arange(32)]          # warps x lanes, sorted by lane
assert (r['lane'][I] == np.arange(32)).all()
bx, by = x[I].min(1)[:, None], y[I].min(1)[:, None]; dx, dy = x[I] - bx, y[I] - by
shapes, cnt = np.unique(np.c_[dx.max(1) + 1, dy.max(1) + 1], axis=0, return_counts=True)
print('warp footprint (x span, y span): count', sorted([(tuple(map(int, s)), int(c)) for s, c in zip(shapes, cnt)], key=lambda a: -a[1])[:4])
pats, c2 = np.unique(np.c_[dx, dy], axis=0, return_counts=True); k = np.argmax(c2)
print('most common lane pattern: %.3f of full warps' % (c2[k] / len(full)))
for j in range(0, 32, 8): print('   lanes %2d..%2d (dx,dy):' % (j, j + 7), [(int(pats[k][j + i]), int(pats[k][32 + j + i])) for i in range(8)])
if H == 1: print('1D: lane i holds index base + i: %.4f; base is a multiple of 32: %.4f' % (np.mean((dx == np.arange(32)).all(1)), np.mean(bx[:, 0] % 32 == 0)))
a = r['t0'][o][st].astype(np.int64); b = np.maximum.reduceat(r['t1'][o].astype(np.int64), st); s = r['sm'][o][st]
avg, peak = [], []
for sm in np.unique(s):
    m = s == sm; T = b[m].max() - a[m].min(); avg.append((b[m] - a[m]).sum() / T)
    ev = np.r_[np.c_[a[m], np.ones(m.sum())], np.c_[b[m], -np.ones(m.sum())]]; ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]; peak.append(np.cumsum(ev[:, 1]).max())
print('warps inside a trace per SM: time average %.1f, peak %d' % (np.mean(avg), max(peak)))
# order in which indices are handed out: base index of the warps of one SM in start order
sm0 = np.flatnonzero(r['sm'][o][full] == r['sm'][o][full][0]); q = sm0[np.argsort(r['t0'][o][full][sm0])]
print('first 24 warp base indices started on one SM:', [int(I[i].min()) for i in q[:24]])
dur = (r['t1'] - r['t0']).astype(float)[o]; wmax = np.maximum.reduceat(dur, st); wmean = np.add.reduceat(dur, st) / sz
print('trace cycles per ray: mean %.0f p99 %.0f | warp max over warp mean %.3f' % (dur.mean(), np.percentile(dur, 99), (wmax / wmean).mean()))

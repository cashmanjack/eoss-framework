"""Offline analysis of the SessExtra_1 `wall` run (no GPU). Prints the per ray comparisons of predictions S1, S2, S4, S5."""
import glob, json, sys
import numpy as np
T = '/dev/shm/sessx'
ses_loop = np.load(T + '/ses_1.npy'); ses_w = np.load(T + '/w_ses.npy'); cnt = np.load(T + '/cnt_1.npy')
w = np.loadtxt(T + '/walk2_out.txt', skiprows=1, dtype=np.int64)
A = json.load(open(sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else '/home/min/a/cashman3/eoss/notes/tethys/sessx/w_all_*.json'))[-1]))
ncand = np.array([len(x) for x in A['cand_rec_off']]); isc = np.array([x[0] for x in A['islog']])
n = len(ses_w); assert n == 40960 == len(ses_loop)
print('rays', n)
print('S1 host driven sessions == loop kernel sessions per ray: %d of %d; mean %.3f vs %.3f' % ((ses_w == ses_loop).sum(), n, ses_w.mean(), ses_loop.mean()))
print('   difference host - loop:', dict(zip(*np.unique(ses_w - ses_loop, return_counts=True))))
slots, prims = cnt[:, 1], cnt[:, 2]
print('mean per ray: leaf slots %.3f (CPU), prims %.3f (CPU), OptiX intersection calls %.3f, our candidate answers %.3f, sessions %.3f' % (slots.mean(), prims.mean(), isc.mean(), ncand.mean(), ses_w.mean()))
print('S5 OptiX calls == CPU prims per ray: %d of %d' % ((isc == prims).sum(), n))
print('   candidate answers == CPU leaf slots per ray: %d of %d; difference answers - slots' % ((ncand == slots).sum(), n), dict(zip(*np.unique(ncand - slots, return_counts=True))))
nc = ses_w - ncand
print('sessions without a candidate per ray (sessions - candidate answers):', dict(zip(*np.unique(nc, return_counts=True))))
ex = ses_w - slots - 1
print('extra (sessions - slots - 1):', dict(zip(*np.unique(ex, return_counts=True))))
print('extra from answers without candidate: sessions - answers - 1:', dict(zip(*np.unique(ses_w - ncand - 1, return_counts=True))))
for k in sorted(set(ex)):
    m = ex == k
    print('extra %d: rays %d, mean max pending %.2f, mean pops with >3 waiting %.2f, mean slots %.1f, mean nodes %.1f' % (k, m.sum(), w[m, 3].mean(), w[m, 4].mean(), slots[m].mean(), cnt[m, 0].mean()))
print('S4: share of rays with extra>=2 and max pending > 3: %.3f; share with extra<=1 and max pending > 3: %.3f' % (((ex >= 2) & (w[:, 3] > 3)).sum() / max(1, (ex >= 2).sum()), ((ex <= 1) & (w[:, 3] > 3)).sum() / max(1, (ex <= 1).sum())))
for c in (0, 1, 2, 3, 4, 5, 6, 8, 10):
    m = w[:, 4] == c
    if m.sum(): print('  pops with >3 waiting == %d: rays %d, mean extra %.3f' % (c, m.sum(), ex[m].mean()))
# order check of candidates: first record offsets against OptiX prims need the GAS record table; done in analyze2 (offsets only here)
print('S2 (order of primitives) is checked separately with the record table')

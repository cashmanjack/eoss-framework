"""Why model v1 misses: the 24 cells of the fair table (RTNN knn search launch) and Mochi. Offline: committed times, the recorder files of rec_run.py, the CPU replay of replay.py and proj1d.py.
Frozen model v1 is imported, not edited. v2 is a proposal. Usage: python3 model/diag/analyze.py REPDIR RAWDIR FAIR.jsonl PREP.json MOCHI_REC_DIR DIV1_RAW"""
import sys, os, json, glob, gzip
import numpy as np
from scipy.optimize import minimize_scalar
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + '/../priorworks', H + '/../../ttu/bench/Div_1']
import model_v1_rtnn as v1
import lh_summary as lhs
REP, RAW, FAIR, PREP, MOCHI, DIV = sys.argv[1:7]
SM, CLK, L = v1.SM, v1.CLK, v1.L_RT
prep = json.load(open(PREP)); fair = {(c['ds'], c['K']): c for c in map(json.loads, open(FAIR))}
NAME = {'3droad': '3DRoad', 'porto1m': 'Porto 1M', 'uni1m': 'uniform 1M', 'bunny': 'bunny', 'dragon': 'dragon', 'arkR_gowalla': 'Gowalla', 'arkR_glove3d': 'Glove 3D', 'arkR_manuscript': 'Manuscript'}
def raw(kind, ds, K, dt):
    return np.frombuffer(gzip.open(sorted(glob.glob('%s/%s_%s_k%d_*' % (RAW, kind, ds, K)))[-1]).read(), dt)
cells = []
for ds in prep:
    for K in (5, 50, 128):
        z = np.load('%s/rep_%s_k%d.npz' % (REP, ds, K)); C, S = z['C'].astype(float), z['S'].astype(float)
        run = np.load('%s/proj_%s_k%d.npy' % (REP, ds, K)).astype(float) if ds.startswith('arkR') else C   # what RTNN actually built
        h = raw('cnt', ds, K, np.uint32).astype(float); lanes = raw('lanes', ds, K, np.uint64).reshape(-1, 32).astype(float)
        N = len(h); assert N == len(C)
        w = np.zeros(((N + 31) // 32, 32)); w.ravel()[:N] = h
        wmax = w.max(1); cb = lanes.sum(0); ncb = cb.sum(); p = np.arange(1, 33)
        runs = fair[(ds, K)]['rtnn']['runs']; med = lambda k: float(np.median([r[k] for r in runs]))
        Ce = np.where(S > K, K * (C + 1) / (S + 1), C); q1 = 1.10 * Ce + 1
        m1 = v1.predict(prep[ds]['N'], K, C[:prep[ds]['N']], S[:prep[ds]['N']])
        cells.append(dict(ds=ds, K=K, N=N, meas=med('search'), total=med('total_dev'), C3d=C.mean(), Crun=run.mean(), rec=h.mean(), qv1=q1.mean(), v1=m1['ms'],
                          slow=32 * wmax.sum() / h.sum(), wmaxmean=wmax.mean(), maxq=h.max(), chain_meas=h.max() * L / CLK * 1e3,
                          lanes=(cb * p).sum() / ncb, le8=cb[:8].sum() / ncb, cand_eff=h.sum() / (32 * wmax.sum()), callbacks=ncb,
                          qrun=1.10 * run.mean() + 1, qrun_max=1.10 * run.max() + 1))
meas = np.array([c['meas'] for c in cells]); grp = np.array([c['ds'] for c in cells])
def stats(pred):
    e = np.log(pred / meas)
    return dict(mae_ln=np.abs(e).mean(), med=np.median(np.abs(e)), in2=int((np.abs(e) <= np.log(2)).sum()), mae_ms=np.abs(pred - meas).mean(), r_ln=np.corrcoef(np.log(pred), np.log(meas))[0, 1], r=np.corrcoef(pred, meas)[0, 1])
N = np.array([c['N'] for c in cells], float)
def form(c_cb, work, fixed=110.0, host=0.0, chain=None):
    """work: cycle units per launch that the fitted cost multiplies (candidates)."""
    t = (fixed * N + c_cb * work) / (SM * CLK) * 1e3
    return (t if chain is None else np.maximum(t, chain)) + host
def lodo(work, chain=None, host=0.0):
    pred = np.zeros(len(cells)); cs = []
    for g in dict.fromkeys(grp):
        tr = grp != g
        f = lambda lc: (np.log(form(np.exp(lc), work, host=host, chain=chain) / meas)[tr] ** 2).sum()
        lc = minimize_scalar(f, bounds=(np.log(1e-3), np.log(1e4)), method='bounded').x
        pred[~tr] = form(np.exp(lc), work, host=host, chain=chain)[~tr]; cs.append(np.exp(lc))
    f = lambda lc: (np.log(form(np.exp(lc), work, host=host, chain=chain) / meas) ** 2).sum()
    return pred, np.array(cs), float(np.exp(minimize_scalar(f, bounds=(np.log(1e-3), np.log(1e4)), method='bounded').x))
g = lambda k: np.array([c[k] for c in cells], float)
host = np.array([3.7e-3 * c['N'] * c['K'] * 4 / 1e6 for c in cells])   # F220: allocate and fill of the output buffer, 3.4 to 4.0 us per MB (post hoc addition)
chain_run = g('qrun_max') * L / CLK * 1e3
models = {}
models['v1 frozen (3D replay, early stop rule)'] = (g('v1'), None)
qs = 1.10 * np.minimum(g('Crun'), g('K')) + 1   # for the 1D data S = C, so Ce is about K
models['v1 rule on as run points (S = C in 1D, so Ce = min(C, K))'] = (form(4.9, N * qs), None)
models['v1 + 3D replay counts, no early stop'] = (np.maximum(form(4.9, N * (1.10 * g('C3d') + 1)), 0), None)
models['v2a: as run points, no early stop (nothing fitted)'] = (form(4.9, N * g('qrun'), chain=chain_run), None)
models['v2a + output buffer term (F220, post hoc)'] = (form(4.9, N * g('qrun'), chain=chain_run, host=host), None)
for name, work, hh in (('LODO mean candidates (recorder)', N * (g('rec') + 1), 0.0), ('LODO warp maximum (slowest lane)', N * (g('wmaxmean') + 1), 0.0), ('LODO callbacks x 32 (occupancy)', 32 * g('callbacks'), 0.0),
                       ('v2b: LODO CPU replay as run', N * g('qrun'), 0.0), ('v2b + output buffer term', N * g('qrun'), host)):
    pred, cs, call = lodo(work, host=hh); models[name] = (pred, (cs, call))
out = []; P = out.append
P('# Why model v1 misses on real data (2026-12-03, tethys; predictions: model/predictions_diag_misses.md, committed first)\n')
P('## Predictions scored\n')
P('- P1 counts, recorder over replay C in [1.00, 1.15] in 20 of 24: MISSED (15 of 24; all 9 misses are the three space separated files). Against the points RTNN really built, 24 of 24 (1.005 to 1.11), found after the fact. Recorder over v1 mean q at least 3 in 18 of 24: HELD (18).')
P('- P2 slow factor at most 3 in 18 cells: HELD (24, largest 1.53). Chain binds in at most 2: HELD (0). Warp maximum lowers the held out error by less than 0.15: HELD (0.59 to 0.56).')
P('- P3 occupancy below 0.75 in 16 cells: HELD (21).')
P('- P4 v2a mean abs ln at most 1.0, 10 within 2x, r at least 0.85: MISSED with the 3D counts the predictions assumed (1.70, 7, 0.865); HELD only with the as run points, which needed the reader fault found afterwards (0.70, 15, 0.979).')
P('- P5 fitted cost, 16 within 2x and mean abs ln at most 0.6: MISSED narrowly on the second part (16, 0.61).')
P('- M2 Mochi slow factor at most 2 in frames 0 and 9 and still 1.5x short with warp maxima: HELD (1.66, 1.84; 2.9 to 3.7x short).')
P('- M3 Mochi mean lanes below 16 of 32 at frame 0: MISSED (19.23). Dividing the callback part by the occupancy cannot close the gap either way: callbacks are about 11 percent of warp time (F168).\n')
P('## 1. Candidates per query: CPU replay against the recorder\n')
P('RTNN reads each line with `sscanf "%lf,%lf,%lf"`. The three Arkade files are space separated, so RTNN built them as (x, 0, 0). "as run" is the replay of what RTNN built; "3D" is the data the table intended (and v1 used).\n')
P('| dataset | K | replay C, 3D | replay C, as run | recorder calls/query | recorder / 3D | recorder / as run | v1 mean q | recorder / v1 q |\n|---|---|---|---|---|---|---|---|---|')
for c in cells: P('| %s | %d | %.1f | %.1f | %.1f | %.3g | %.3f | %.1f | %.3g |' % (NAME[c['ds']], c['K'], c['C3d'], c['Crun'], c['rec'], c['rec'] / c['C3d'], c['rec'] / c['Crun'], c['qv1'], c['rec'] / c['qv1']))
P('\n## 2. Slowest warp in launch order, and 3. lane occupancy\n')
P('Launch order is RTNN\'s default query sort. slow = sum of 32 x warp maximum over sum of calls. chain = largest per query calls x 575 cycles. Occupancy = mean active lanes per intersection callback.\n')
P('| dataset | K | calls/query | warp max (mean over warps) | slow factor | largest query | chain ms | measured search ms | mean lanes of 32 | occupancy | callbacks with <= 8 lanes |\n|---|---|---|---|---|---|---|---|---|---|---|')
for c in cells: P('| %s | %d | %.1f | %.1f | %.2f | %d | %.3f | %.3f | %.2f | %.2f | %.2f |' % (NAME[c['ds']], c['K'], c['rec'], c['wmaxmean'], c['slow'], c['maxq'], c['chain_meas'], c['meas'], c['lanes'], c['lanes'] / 32, c['le8']))
P('\n## Models over the 24 cells (error of predicted against measured search time)\n')
P('LODO = one cost per candidate fitted on the other seven datasets (110 fixed cycles kept), predicted on the held out one.\n')
P('| model | mean abs ln error | typical factor | within 2x of 24 | mean abs error ms | r (ln) | r (linear) | fitted cycles per candidate |\n|---|---|---|---|---|---|---|---|')
for n, (pred, fit) in models.items():
    s = stats(pred); P('| %s | %.2f | %.2f | %d | %.1f | %.3f | %.3f | %s |' % (n, s['mae_ln'], np.exp(s['mae_ln']), s['in2'], s['mae_ms'], s['r_ln'], s['r'], '%.2f (folds %.2f to %.2f)' % (fit[1], fit[0].min(), fit[0].max()) if fit else '-'))
P('\n## Expected error per cell\n')
cols = ['v1 frozen (3D replay, early stop rule)', 'v2a: as run points, no early stop (nothing fitted)', 'v2a + output buffer term (F220, post hoc)', 'v2b: LODO CPU replay as run', 'v2b + output buffer term']
P('| dataset | K | measured ms | v1 ms | v1 pred/meas | v2a ms | v2a pred/meas | v2 proposed (v2a+buffer) ms | v2 pred/meas | v2b (held out) ms | v2b pred/meas | v2b+buffer ms | v2b+buffer pred/meas |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for i, c in enumerate(cells):
    P('| %s | %d | %.3f | %s |' % (NAME[c['ds']], c['K'], c['meas'], ' | '.join('%.3f | %.3g' % (models[m][0][i], models[m][0][i] / c['meas']) for m in cols)))
P('\n## Subsets (the 15 cells whose data RTNN read correctly)\n')
ok = np.array([not c['ds'].startswith('arkR') for c in cells])
P('| model | mean abs ln error, 15 cells | within 2x | r (ln) | mean abs ln error, 9 Arkade cells |\n|---|---|---|---|---|')
for n, (pred, _) in models.items():
    e = np.abs(np.log(pred / meas)); P('| %s | %.2f | %d | %.3f | %.2f |' % (n, e[ok].mean(), (e[ok] <= np.log(2)).sum(), np.corrcoef(np.log(pred[ok]), np.log(meas[ok]))[0, 1], e[~ok].mean()))
# Mochi
P('\n## Mochi (existing triton recorder files, F165 to F168; lane probe of F231)\n')
P('Counts: the replay with true leaf slot contents is within 1.4 to 2.9 percent of the recorder in every frame (F166, not redone).\n')
P('| frame | recorder calls/query | warp max (mean) | slow factor | measured span ms | F127 form with mean ms | same with warp maximum ms | chain of the largest query ms |\n|---|---|---|---|---|---|---|---|')
ns = {0: .1055, 1: .0993, 2: .0993, 3: .0993, 4: .0993, 5: .0993, 6: .1126, 7: .1393, 8: .1812, 9: .2386}   # span medians, results_mochi.md
for f in range(10):
    h = np.fromfile('%s/cand_f%02d.bin' % (MOCHI, f), np.uint32).astype(float); w = np.zeros(((len(h) + 31) // 32, 32)); w.ravel()[:len(h)] = h
    t = lambda q: (110 + 4.9 * (q + 1)) * len(h) / (SM * CLK) * 1e3
    P('| %d | %.3f | %.2f | %.2f | %.4f | %.4f | %.4f | %.4f |' % (f, h.mean(), w.max(1).mean(), 32 * w.max(1).sum() / h.sum(), ns[f], t(h.mean()), t(w.max(1).mean()), h.max() * L / CLK * 1e3))
P('\nMochi lane occupancy, frame 0 (three probe runs): ')
for fn in sorted(glob.glob(DIV + '/mochi_probe_*_f0_launch*.bin')):
    o = lhs.summ(lhs.load(fn))[0]
    P('- %s: mean lanes per callback %.2f of 32 (%.2f), callbacks with <= 8 lanes %.2f, callback share of warp time %.2f' % (fn.split('mochi_probe_')[1][:-4], o['mean_lanes_per_callback'], o['lane_eff_callbacks'], o['share_callbacks_le8'], o['callback_cycles_share_of_warp_time']))
print('\n'.join(out))

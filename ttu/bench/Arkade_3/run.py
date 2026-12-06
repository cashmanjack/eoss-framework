"""Arkade_3 (predictions: model/predictions_arkade_porto_baseline.md): Arkade (OptiX only, no TTU instruction) on Porto 1M, R 0.00128, K 50, 10,000 queries (the first 10,000 points), RTX 6000 Ada GPU 1.
Same Arkade build and timer as Arkade_2 time2 (CUDA events around owlLaunch2D, ARK_REPS loop, first launch discarded).

    /usr/bin/python3 run.py data | exact | time"""
import json, os, re, statistics as st, subprocess, sys, time
import numpy as np
from scipy.spatial import cKDTree
TOP = '/dev/shm/ark3'; RAW = '/local/scratch/a/cashman3/raw/ark3'
SRC = '/local/scratch/a/cashman3/thirdparty/pw/data/porto1m.csv'; ARK = os.path.expanduser('~/thirdparty/div1/ark/build_fixed')
K, NQ, R = 50, 10000, float(np.float32(0.00128))
ENV = dict(os.environ, DEVOUT='1', CB_OFF='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1')
stamp = lambda: time.strftime('%Y%m%dT%H%M%S')


def idle():
    if subprocess.run(['nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(): sys.exit('STOP: GPU 1 has a compute process')


def data():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    S = np.loadtxt(SRC, delimiter=',', dtype=np.float64); s = float((S.max(0) - S.min(0)).max()); N = ((S - S.min(0)) / s).astype(np.float32)[:, :2]
    Q = N[:NQ]
    with open(TOP + '/ark_porto.txt', 'x') as f: f.write('\n'.join('%.9f,%.9f' % (x, y) for x, y in np.vstack([N, Q])) + '\n')
    P = np.loadtxt(TOP + '/ark_porto.txt', delimiter=',')[:len(N)].astype(np.float32).astype(np.float64); tree = cKDTree(P)
    cnt = tree.query_ball_point(P[:NQ], R, return_length=True)
    print('points', len(N), 'scale', s, 'R', R, 'queries', NQ, 'within R per query: mean %.0f median %d max %d, fewer than %d: %d' % (cnt.mean(), np.median(cnt), cnt.max(), K, (cnt < K).sum()))


def truth():
    A = np.loadtxt(TOP + '/ark_porto.txt', delimiter=',').astype(np.float32).astype(np.float64); P, Q = A[:-NQ], A[-NQ:]
    d, i = cKDTree(P).query(Q, k=K, distance_upper_bound=R * (1 + 1e-4), workers=-1)
    return np.where(np.isfinite(d), d ** 2, np.inf), np.where(np.isfinite(d), i, -1)


def exact():
    idle(); out = TOP + '/ark_out.bin'
    if os.path.exists(out): os.remove(out)
    p = subprocess.run(['timeout', '-k', '2', '300', ARK + '/sample01-knn', TOP + '/ark_porto.txt', '1000000', str(NQ), repr(R)], cwd=ARK, env=dict(ENV, ARK_OUT=out), capture_output=True, text=True)
    if p.returncode or not os.path.exists(out): sys.exit('STOP Arkade\n' + (p.stdout + p.stderr)[-1500:])
    a = np.fromfile(out, np.dtype([('ind', '<i4'), ('dist', '<f4')])).reshape(NQ, K); ai, ad = a['ind'].astype(np.int64), a['dist'].astype(np.float64)
    td2, ti = truth()
    # Arkade's distance is squared or not: pick by comparing the first finite entry against the truth
    srt = lambda i, d: (np.take_along_axis(i, np.argsort(np.where(i >= 0, d, np.inf), 1, kind='stable'), 1), np.take_along_axis(np.where(i >= 0, d, np.inf), np.argsort(np.where(i >= 0, d, np.inf), 1, kind='stable'), 1))
    si, sd = srt(ai, ad); ti_, td_ = srt(ti, td2)
    dd = sd if np.isfinite(sd).any() and np.nanmedian(np.where(np.isfinite(sd) & np.isfinite(td_), np.abs(sd - td_) / (td_ + 1e-30), np.nan)) < 1e-3 else sd ** 2
    nn_a, nn_t = (si >= 0).sum(1), (ti_ >= 0).sum(1)
    fin = np.isfinite(dd) & np.isfinite(td_)
    close = np.where(fin, np.abs(np.where(fin, dd, 0) - np.where(fin, td_, 0)) <= 1e-5 * np.where(fin, td_, 0) + 1e-12, True).all(1) & (np.isfinite(dd) == np.isfinite(td_)).all(1)
    r = dict(queries=NQ, count_differs=int((nn_a != nn_t).sum()), distances_differ=int((~close).sum()), mean_entries=float(nn_a.mean()), under_K=int((nn_t < K).sum()), kernel_line=[l for l in p.stdout.splitlines() if 'KERNEL' in l][:3])
    print(json.dumps(r)); json.dump(r, open('%s/exact_%s.json' % (RAW, stamp()), 'x'))


def timing():
    rows = []
    for rep in range(3):
        idle()
        p = subprocess.run(['timeout', '-k', '2', '300', ARK + '/sample01-knn', TOP + '/ark_porto.txt', '1000000', str(NQ), repr(R)], cwd=ARK, env=dict(ENV, ARK_REPS='10'), capture_output=True, text=True)
        m = re.search(r'KERNEL_REPS((?: [0-9.]+)+)', p.stdout)
        if not m: sys.exit('STOP: no KERNEL_REPS line\n' + p.stdout[-1500:] + p.stderr[-800:])
        a = [float(x) for x in m.group(1).split()]; rows.append(a)
        print(rep, 'median %.3f ms (min %.3f max %.3f)' % (st.median(a), min(a), max(a)), flush=True)
    json.dump(rows, open('%s/time_%s.json' % (RAW, stamp()), 'x'))
    print('median of process medians %.3f ms (Porto 1M points, %d queries, K 50, R %.5f, Arkade OptiX only, RTX 6000 Ada GPU 1)' % (st.median(st.median(a) for a in rows), NQ, R))


if __name__ == '__main__': dict(data=data, exact=exact, time=timing)[sys.argv[1]]()

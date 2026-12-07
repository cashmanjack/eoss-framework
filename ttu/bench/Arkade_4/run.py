"""Arkade_4 (predictions: model/predictions_l3_runs.md task 2): the K 50 register heap rehost on Porto 1M, R 0.00128, 10,000 queries (+112 pad), against Arkade (Arkade_3: 730.7 ms). RTX 6000 Ada GPU 1.
Stage gate first, one warp hit and miss, 512 queries, then the full launch only if 20 x the 512 launch < 10 s. Span timed: ttu_one + post kernel (events, no sync between), warm, median of the repeats.

    /usr/bin/python3 run.py data | build | gate | first | ladder | exact | time"""
import importlib.util, json, os, re, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BENCH = os.path.join(HERE, '..')
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
O1 = load('occ1', os.path.join(BENCH, 'Occ_1', 'run.py'))
A3 = load('ark3', os.path.join(BENCH, 'Arkade_3', 'run.py'))
TOP = '/dev/shm/ark4'; RAW = '/local/scratch/a/cashman3/raw/ark4'; O1.TOP = TOP; O1.RAW = RAW
RE, S3, VENV, ENV = O1.RE, O1.S3, O1.VENV, O1.ENV
sys.path.insert(0, os.path.join(O1.ROOT, 'ttu', 'config')); import stagegate
K, NQ, NQP, R, HUGE = 50, 10000, 10112, A3.R, '3.4028234e38'; W, B = 2, 158
FLAGS = ['--timing', '--fix', '3', '--sched', '--cap', '64', '--knn', 'full', '--knn-k', '50']
HOST = ['--recpts', '--compact', '--cap', '64', '--knn', 'full', '--knn-k', '50', '--test-r2', HUGE, '--nocpu']
S1 = TOP + '/k50_s1'; S0 = TOP + '/k50_s0'


def data():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    L = open('/dev/shm/ark3/ark_porto.txt').read().split('\n')[:1000000 + NQ]; P = L[:1000000]; Q = L[1000000:]; Q = Q + P[:NQP - NQ]
    w = lambda f, rows, z: open(f, 'x').write('\n'.join(r + ',' + z for r in rows) + '\n')
    w(TOP + '/pts.csv', P, '0'); w(TOP + '/q.csv', Q, '0'); w(TOP + '/q_w.csv', Q[:32], '0'); w(TOP + '/q_far.csv', Q[:32], '1'); w(TOP + '/q512.csv', Q[:512], '0')


def build():
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + RE, '-o', TOP + '/rtnn_host', RE + '/rtnn_host.cu', '-lcuda'], check=True, env=ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + RE, '-o', TOP + '/rtnn_dev.ptx', RE + '/rtnn_dev.cu'], check=True, env=ENV, capture_output=True)
    T = load('tsem', os.path.join(BENCH, 'Trav_sem', 'run.py')); open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for out, stage, rounds in ((S0, 0, 1), (S1, 1, 400000)):
        p = subprocess.run([VENV, RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', out, '--rounds', str(rounds)] + FLAGS, capture_output=True, text=True, env=ENV)
        if p.returncode: sys.exit(p.stdout + p.stderr)
        c = subprocess.run([VENV, S3 + '/check_seq.py', out], capture_output=True, text=True, env=ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print(out, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def opts(q, w, b, extra=()): return ['--load-pts', TOP + '/pts.csv', '--load-q', q, '--r', repr(R), '--warps', str(w), '--blocks', str(b)] + HOST + list(extra)


def gate():
    cases = [(S0, [RAW, 's0_%s' % os.path.basename(q), '--mode', 'inject', '--stats-only'] + opts(q, w, b)) for q, w, b in ((TOP + '/q_w.csv', 1, 1), (TOP + '/q_far.csv', 1, 1), (TOP + '/q512.csv', W, 8), (TOP + '/q.csv', W, B))]
    k = stagegate.suite(S1, cases, RE + '/rtnn_run.py', env=ENV); print('stage 0 passed: %d cases' % k, flush=True)


def ours(label, q, w, b, rep, out=None):
    ex = ['--topk', str(K), '--topk-heap', '--repeat', str(rep)] + (['--topk-out', out] if out else [])
    return O1.invoke(S1, label, ['--mode', 'real', '--stats-only'] + opts(q, w, b, ex), tolerate=True)


def ms(j): return max(j['ttu_ms'])


def first():
    for tag, q in (('hit', 'q_w'), ('far', 'q_far')):
        f = '%s/first_%s_%s.bin' % (RAW, tag, O1.stamp()); j = ours('first_' + tag, TOP + '/%s.csv' % q, 1, 1, 2, f)
        a = np.fromfile(f, np.int32)[:32 * K].reshape(32, K); print('one warp %s: unfinished %d, ttu ms %s, lists with entries %d of 32' % (tag, j['unfinished'], j['ttu_ms'], int((a >= 0).any(1).sum())), flush=True)
        if j['unfinished'] or (tag == 'far' and (a >= 0).any()): sys.exit('STOP')


def ladder():
    f = '%s/l512_%s.bin' % (RAW, O1.stamp()); j = ours('l512', TOP + '/q512.csv', W, 8, 3, f)
    t = ms(j); print('512 queries: unfinished %d, ttu ms %s, 20x = %.0f ms' % (j['unfinished'], j['ttu_ms'], 20 * t), flush=True)
    if j['unfinished'] or 20 * t > 10000: sys.exit('STOP: ladder rule')


def truth_lists(f):
    raw = np.fromfile(f, np.int32); n = len(raw) // (2 * K); oi = raw[:n * K].reshape(n, K); od = raw[n * K:].view(np.float32).reshape(n, K).astype(np.float64)
    return oi[:NQ], np.where(oi[:NQ] >= 0, od[:NQ], np.inf)


def exact():
    f = '%s/full_%s.bin' % (RAW, O1.stamp()); j = ours('full', TOP + '/q.csv', W, B, 2, f); print('full: unfinished %d ttu ms %s' % (j['unfinished'], j['ttu_ms']), flush=True)
    if j['unfinished'] or max(j['ttu_ms']) > 10000: sys.exit('STOP')
    oi, od = truth_lists(f); td2, ti = A3.truth(); td2 = np.where(np.isfinite(td2), td2, np.inf)
    ak = '/dev/shm/ark3/ark_out.bin'; a = np.fromfile(ak, np.dtype([('ind', '<i4'), ('dist', '<f4')])).reshape(NQ, K); ai, ad = a['ind'].astype(np.int64), a['dist'].astype(np.float64)
    def srt(i, d):
        d = np.where(i >= 0, d, np.inf); o = np.argsort(d, 1, kind='stable'); return np.take_along_axis(i, o, 1), np.take_along_axis(d, o, 1)
    si, sd = srt(ai, ad); ti_, td_ = srt(ti, td2); oi_, od_ = srt(oi.astype(np.int64), od)
    if np.nanmedian(np.where(np.isfinite(sd) & np.isfinite(td_), np.abs(sd - td_) / (td_ + 1e-30), np.nan)) >= 1e-3: sd = np.where(np.isfinite(sd), sd ** 2, np.inf)
    def cmp(x, y):
        fin = np.isfinite(x) & np.isfinite(y); same = (np.isfinite(x) == np.isfinite(y)).all(1)
        close = np.where(fin, np.abs(np.where(fin, x, 0) - np.where(fin, y, 0)) <= 1e-5 * np.where(fin, y, 0) + 1e-12, True).all(1)
        return int((~(same & close)).sum())
    res = dict(queries=NQ, ours_vs_cpu=cmp(od_, td_), arkade_vs_cpu=cmp(sd, td_), ours_vs_arkade=cmp(od_, sd), mean_entries=float((oi >= 0).sum(1).mean()))
    print(json.dumps(res)); json.dump(res, open('%s/exact_%s.json' % (RAW, O1.stamp()), 'x'))
    if res['ours_vs_cpu']: sys.exit('STOP: ours differs from the CPU')


def timing():
    rows = []
    for p in range(3):
        j = ours('time%d' % p, TOP + '/q.csv', W, B, 11); t = j['ttu_ms'][1:]; rows.append(t)
        print(p, 'median %.3f ms (min %.3f max %.3f), topk post %.3f, unfinished %d' % (st.median(t), min(t), max(t), st.median(j['topk_ms'][1:]), j['unfinished']), flush=True)
        if max(t) > 10000: sys.exit('STOP: launch over 10 s')
    json.dump(rows, open('%s/time_%s.json' % (RAW, O1.stamp()), 'x'))
    print('median of process medians %.3f ms (Porto 1M, 10,112 lanes, K 50, R 0.00128, RTX 6000 Ada GPU 1); Arkade 730.7 ms' % st.median(st.median(t) for t in rows))


if __name__ == '__main__': dict(data=data, build=build, gate=gate, first=first, ladder=ladder, exact=exact, time=timing)[sys.argv[1]]()

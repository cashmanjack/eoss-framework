"""Energy_4 (predictions: model/predictions_matched_energy.md): energy per query of our exact kNN at MATCHED query counts against CLOVER hubs, RTX 6000 Ada, GPU 1, K 16.
Inputs: uniform 262,144 (queries = points) and Porto 1M with queries = points (1,000,000). Our side is Knn_3 unchanged (end to end build, cap 64) with only the Porto query count changed
and the directories moved to /dev/shm/knnq; sustained windows and sampler as Energy_2 krun; CLOVER side is Energy_3 clover_energy on the SAME point files.
Stage gate (stage 0 first), smallest launch first, hit and miss cases (Knn_3 cases), every list checked against the CPU exact lists.

    /usr/bin/python3 run.py data | build | gate | first | one NAME | ours NAME:REPS ... | clover [NAME ...]"""
import importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BENCH = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(BENCH, 'Energy_2'))
import sampler  # noqa: E402


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


TOP = '/dev/shm/knnq'; RAW = '/local/scratch/a/cashman3/raw/knnq'
K3 = load('k3', os.path.join(BENCH, 'Knn_3', 'run.py'))
K3.TOP = K3.K1.TOP = K3.A.TOP = K3.O.TOP = TOP; K3.RAW = K3.K1.RAW = K3.A.RAW = K3.O.RAW = RAW
K3.CAPS = (64,); K3.SETS['porto']['q'] = 1000000; K3.K1.SETS = K3.SETS
os.makedirs(RAW, exist_ok=True)


ROUNDS = int(os.environ.get('E4_ROUNDS', '1000'))   # traversal rounds of the stage 1 build (Knn_3: 1000; Porto 1M with all queries needs more: F705)
_bdir = K3.bdir
K3.bdir = lambda cap, what: _bdir(cap, what) + ('_r%d' % ROUNDS if what == '_s1' and ROUNDS != 1000 else '')


EXTRA = {'porto65k': 65536, 'porto131k': 131072, 'porto262k': 262144}   # Porto, first N points as points AND queries (the 1M run is refused by the round budget, F705)
for _n, _c in EXTRA.items():
    if os.path.exists('%s/pts_%s.csv' % (TOP, _n)): K3.SETS[_n] = dict(n=_c, q=_c, r0=K3.SETS['porto']['r0'], cap=8192)
if os.path.exists(TOP + '/q_portoq.csv'): K3.SETS['portoq'] = dict(n=1000000, q=999999, r0=K3.SETS['porto']['r0'], cap=8192)   # Porto 1M, queries = points without the one far outlier (F710)


def outlier():
    """Porto 1M, queries = all points but the one whose 16th neighbour is beyond the 15th round radius (CPU: 0.718 against 0.0703)."""
    from scipy.spatial import cKDTree
    P = open(TOP + '/pts_porto.csv').readlines(); A = np.array([[float(x) for x in l.split(',')] for l in P], np.float32).astype(np.float64)
    d16 = cKDTree(A).query(A, k=16, workers=-1)[0][:, -1]; r15 = K3.SETS['porto']['r0'] * 2 ** 14; bad = np.where(d16 > r15)[0]
    print('queries beyond the 15 round radius %.4g: %d (index %s, 16th neighbour %s)' % (r15, len(bad), bad.tolist(), d16[bad].tolist()))
    keep = np.ones(len(P), bool); keep[bad] = False
    if not os.path.exists(TOP + '/pts_portoq.csv'): os.symlink(TOP + '/pts_porto.csv', TOP + '/pts_portoq.csv')
    with open(TOP + '/q_portoq.csv', 'w') as f: f.writelines(l for l, k in zip(P, keep) if k)


def data():
    K3.K1.data()
    for n, c in EXTRA.items():
        for w in ('pts', 'q'):
            f = '%s/%s_%s.csv' % (TOP, w, n)
            if not os.path.exists(f): open(f, 'w').writelines(open(TOP + '/pts_porto.csv').readlines()[:c])


def build():
    for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, ROUNDS)):
        path = K3.bdir(64, what)
        if os.path.exists(path): print(path, 'exists, kept'); continue
        fl = ['--timing', '--fix', '3', '--sched', '--cap', '64', '--knn', 'full']
        p = subprocess.run([K3.O.VENV, K3.O.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', path, '--rounds', str(rounds)] + fl, capture_output=True, text=True, env=K3.O.ENV)
        if p.returncode: sys.exit(p.stdout + p.stderr)
        c = subprocess.run([K3.O.VENV, K3.O.S3 + '/check_seq.py', path], capture_output=True, text=True, env=K3.O.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (path, c.stdout[-3000:]))
        print(path, 'check_seq ALL PASS', open(path + '.checked').read().strip()[:16], flush=True)


def gate(): K3.gate()
def first(): K3.first()


def ours(reps_by_input):   # {input: reps}
    out = {}
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(K3.A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=K3.O.ENV, capture_output=True)
    for n, reps in reps_by_input.items():
        s = K3.SETS[n]; idle = sampler.idle(4.0); K3.warm()
        with sampler.Sampler() as S:
            j, ids, d = K3.ours(n, reps, [], 'sust_%s' % n)
            R = j['reps']
        w = K3.wrong(n, ids, d)
        if w or max(x['left_active'] for x in R): sys.exit('STOP: %d wrong lists for %s' % (w, n))
        k = len(R) // 4; keep = R[k:]; t0, t1 = keep[0]['t0'], keep[-1]['t1']
        e = S.energy(t0, t1); c, p, u = S.window(t0, t1); nq = s['q']; tot = [x['total'] for x in keep]
        row = dict(who='ours', input=n, points=s['n'], queries=nq, K=16, searches=len(keep), window_s=t1 - t0, search_ms_loop=(t1 - t0) / len(keep) * 1000, search_ms_median=st.median(tot), nvml_J=(e or 0) / 1000, nvml_W=(e or 0) / 1000 / (t1 - t0),
                   mean_power_W=st.mean(p), clock_median=st.median(c), clock_min=min(c), clock_max=max(c), util_mean=st.mean(u), idle_W=idle, gross_uJ_per_query=(e or 0) * 1e3 / (len(keep) * nq),
                   net_uJ_per_query=((e or 0) / 1000 - idle * (t1 - t0)) * 1e6 / (len(keep) * nq), wrong=w, rounds=len(R[-1]['rounds']))
        out[n] = row; print(json.dumps(row), flush=True)
    json.dump(out, open('%s/sust_knn_%s.json' % (RAW, K3.O.stamp()), 'x'), indent=1)


def clover(names=None):
    E3 = load('e3', os.path.join(BENCH, 'Energy_3', 'run.py'))
    E3.TOP = '/dev/shm/e3'; E3.RAW = RAW + '/clover'
    E3.ROWS = {'uniform': (2, TOP + '/pts_uniform.csv', 262144, 262144, 1000)}
    E3.ROWS['porto1m'] = (2, TOP + '/pts_porto.csv', 1000000, 1000000, 1000)
    E3.ROWS.update({n: (2, '%s/pts_%s.csv' % (TOP, n), c, c, 1000) for n, c in EXTRA.items()})
    if not os.path.exists(E3.TOP + '/clover_energy'): E3.build()
    for nm in (names or E3.ROWS): E3.row(nm)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'ours': ours({a.split(':')[0]: int(a.split(':')[1]) for a in sys.argv[2:]})
    elif c == 'clover': clover(sys.argv[2:])
    else: dict(data=data, build=build, gate=gate, first=first, outlier=outlier)[c]()

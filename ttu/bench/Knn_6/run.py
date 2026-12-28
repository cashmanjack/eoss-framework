"""CLOVER scope at K 16 (predictions: model/predictions_clover_scope16.md, committed first). Ours (the Knn_3 end to end build, cap 64) and CLOVER hubs, every point a query,
Porto 1M, Gowalla, Glove 3D, uniform 1M. GPU 1. Raw on local scratch, timestamped, never overwritten.

    /usr/bin/python3 run.py data | build | gate | first | ours NAME [REPS] | hubs NAME [REPS]
Points: the first N rows of the files of results_fair_table.md, shifted and scaled to the unit cube by the largest extent (same bytes for both methods)."""
import glob, importlib.util, json, os, re, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


k3 = load_mod('k3', os.path.join(HERE, '..', 'Knn_3', 'run.py'))
K1, A, O = k3.K1, k3.A, k3.O
TOP = '/dev/shm/knn4'; RAW = '/local/scratch/a/cashman3/raw/knn4'
for m in (K1, A, O, k3): m.TOP = TOP; m.RAW = RAW
PW = '/local/scratch/a/cashman3/thirdparty/pw'
PREP = os.path.expanduser('~/eoss/notes/q40/fair_prep_20261117T231026.json')   # start radii (private notes, raw coordinates)
FILES = {'porto1m': ('porto1m', 'porto1m.csv'), 'gowalla': ('arkR_gowalla', 'arkR_gowalla.txt'), 'glove3d': ('arkR_glove3d', 'arkR_glove3d.txt'), 'uniform1m': ('uni1m', 'uni1m.csv')}
ORDER = ['uniform1m', 'porto1m', 'glove3d', 'gowalla']
ORDER_T = [n + '_t' for n in ORDER]   # same points, start radius = median 16th neighbour distance of 3,000 sampled queries / 4 (ours tuned)
K = 16
os.makedirs(RAW, exist_ok=True); os.makedirs(TOP, exist_ok=True)


def read_pts(name):
    key, f = FILES[name]; N = json.load(open(PREP))[key]['N']
    a = np.array(open('%s/data/%s' % (PW, f)).read().replace(',', ' ').split(), dtype=np.float64).reshape(-1, 3)[:N]
    return a, json.load(open(PREP))[key]['start_radius']


def sets():
    s = {}
    for name in ORDER + ORDER_T:
        f = '%s/info_%s.json' % (TOP, name)
        if os.path.exists(f): s[name] = json.load(open(f))
    return s


def use_sets():
    k3.SETS.clear(); k3.SETS.update(sets()); K1.SETS = k3.SETS


def data():
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + O.RE, '-o', TOP + '/rtnn_host', O.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=O.ENV, capture_output=True)
    for ptx, extra in (('rtnn_dev.ptx', []), ('rtnn_dev_dirx.ptx', ['-DDIRX'])):
        subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', TOP + '/' + ptx, O.RE + '/rtnn_dev.cu'] + extra, check=True, env=O.ENV, capture_output=True)
    sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); T = load_mod('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py'))
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for name in ORDER:
        S, r0 = read_pts(name); s = float((S.max(0) - S.min(0)).max())
        P = ((S - S.min(0)) / s).astype(np.float32)
        O.save('pts_%s.csv' % name, P); os.system('cp %s/pts_%s.csv %s/q_%s.csv' % (TOP, name, TOP, name))
        info = dict(n=len(P), q=len(P), r0=float(np.float32(r0 / s)), cap=0, scale=s)
        json.dump(info, open('%s/info_%s.json' % (TOP, name), 'w')); print(name, info, flush=True)


def data_t():
    from scipy.spatial import cKDTree
    for name in ORDER:
        P = k3.K1.load(name, 'pts').astype(np.float64); rng = np.random.default_rng(5); qi = rng.choice(len(P), 3000, replace=False)
        d, _ = cKDTree(P).query(P[qi], k=17, workers=-1); r = float(np.float32(np.median(d[:, 16]) / 4))
        for w in ('pts', 'q'):
            if not os.path.exists('%s/%s_%s_t.csv' % (TOP, w, name)): os.symlink('%s/%s_%s.csv' % (TOP, w, name), '%s/%s_%s_t.csv' % (TOP, w, name))
        info = json.load(open('%s/info_%s.json' % (TOP, name))); info['r0'] = r
        json.dump(info, open('%s/info_%s_t.json' % (TOP, name), 'w')); print(name + '_t', info, flush=True)


def build():
    use_sets(); k3.build()


def gate():
    use_sets(); k3.gate()


def first():
    use_sets(); k3.first()


def warm_bin():
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)


def invoke_tolerant(build, label, extra):
    """As O.invoke, but E2E_TOLERATE=1: an unfinished query (cap overflow) is counted and dropped, not a stop. A device error or a non zero exit is still a stop."""
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip(): sys.exit('STOP: GPU not empty')
    p = subprocess.run([O.VENV, O.RE + '/rtnn_run.py', build, RAW, label] + extra, capture_output=True, text=True, env=dict(O.ENV, E2E_TOLERATE='1'), timeout=120)
    m = re.search(r'raw file (\S+)', p.stdout)
    if not m or 'exit 0' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(m[1]))
    if j.get('ttu_status', 'no error') != 'no error': sys.exit('STOP status %s %s' % (label, j.get('ttu_status')))
    return j


def ours(name, reps=11):
    """Whole search, every point a query. Failure = a query whose list is not the exact 16 nearest (this includes every unfinished query)."""
    use_sets(); n = name; warm_bin(); k3.warm()
    lf = '%s/lists_ours_%s_%s.bin' % (RAW, n, O.stamp())
    j = invoke_tolerant(k3.bdir(64, '_s1'), 'knn6_%s' % n, ['--mode', 'real', '--stats-only'] + k3.hopts(64) + k3.e2e_args(n, reps, ['--e2e-lists', lf]))
    a = k3.lists_of(lf); ids, d = a[:, :16].copy(), a[:, 16:].copy().view(np.float32)
    w = k3.wrong(n, ids, d); left = max(x['left_active'] for x in j['reps'])
    rows = j['reps'][1:]; med = lambda f: st.median(f(x) for x in rows)
    dev = lambda x: x['tree_build'] + x['extra_optix_launch'] + x['point_table'] + x['search_launch']
    r = dict(input=n, N=k3.SETS[n]['n'], queries=k3.SETS[n]['q'], K=K, reps=len(rows), failed=w, unfinished=j['unfinished'] // reps, left_active=left, device_ms=med(dev), device_min=min(map(dev, rows)), device_max=max(map(dev, rows)),
             total_ms=med(lambda x: x['total']), tree_build=med(lambda x: x['tree_build']), search_launch=med(lambda x: x['search_launch']), point_table=med(lambda x: x['point_table']),
             extra=med(lambda x: x['extra_optix_launch']), download=med(lambda x: x['download']), prep_upload=med(lambda x: x['prep_upload']), host=med(lambda x: x['host']), rounds=j['reps'][-1]['rounds'])
    json.dump(r, open('%s/ours_%s_%s.json' % (RAW, n, O.stamp()), 'x'))
    print(json.dumps(r), flush=True)
    if w or left or j['unfinished']: print('FAILURES: %d of %d queries not exact (%d dropped as unfinished, %d still active)' % (w, r['queries'], j['unfinished'] // reps, left), flush=True)


CLV = PW + '/clv3'


def hubs_build():
    for src, out in (('clover_bench.cu', 'clover_bench'), ('clover_bench_host.cu', 'clover_bench_host')):
        subprocess.run(['nvcc', '-O3', '-DNDEBUG', '-arch=sm_89', '-std=c++20', '-w', '-I' + CLV + '/include', '-DCLOVER_SRC=' + CLV + '/src', os.path.join(HERE, '..', '..', '..', 'model', 'priorworks', src)]
                       + sorted(glob.glob(CLV + '/include/treelogy/GPU/knearestneighbor/kdtree/gpu_non_lockstep/*.cu')) + ['-o', TOP + '/' + out], check=True, env=dict(O.ENV))


def hubs(name, reps=11):
    """CLOVER hubs, every point a query: its own device span (index build + search, no copies) and the host wall time of the whole call, from two binaries; all N lists checked in full."""
    use_sets(); n = name; N = k3.SETS[n]['n']; f = TOP + '/pts_%s.csv' % n
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1')
    if subprocess.run(['nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(): sys.exit('STOP: GPU 1 has a compute process')
    dump = '%s/hubs_lists_%s_%s.bin' % (RAW, n, O.stamp())
    p1 = subprocess.run(['timeout', '-k', '2', '600', TOP + '/clover_bench', '2', f, str(N), str(N), str(K), str(reps), '1000', '7', dump], env=env, capture_output=True, text=True)
    open('%s/hubs_dev_%s_%s.txt' % (RAW, n, O.stamp()), 'x').write(p1.stdout + p1.stderr)
    if p1.returncode: sys.exit('STOP hubs device run rc %d\n%s' % (p1.returncode, (p1.stdout + p1.stderr)[-1500:]))
    p2 = subprocess.run(['timeout', '-k', '2', '600', TOP + '/clover_bench_host', '2', f, str(N), str(N), str(K), str(reps), '0'], env=env, capture_output=True, text=True)
    open('%s/hubs_host_%s_%s.txt' % (RAW, n, O.stamp()), 'x').write(p2.stdout + p2.stderr)
    if p2.returncode: sys.exit('STOP hubs host run rc %d\n%s' % (p2.returncode, (p2.stdout + p2.stderr)[-1500:]))
    span = [int(x) for x in re.findall(r'^(\d+), rep', p1.stdout, re.M)]
    hostw = [int(x) for x in re.findall(r'HOSTWALL_NS (\d+)', p2.stdout)]
    print('span lines:', [l for l in p1.stdout.splitlines() if 'rep' not in l.lower()][:6], flush=True)
    r = dict(input=n, N=N, queries=N, K=K, span_ns=span, hostwall_ns=hostw, dump=dump)
    json.dump(r, open('%s/hubs_%s_%s.json' % (RAW, n, O.stamp()), 'x')); print(json.dumps(r), flush=True)


def hubs_check(name):
    """Full check of the dumped lists against the CPU kd tree (all N queries)."""
    use_sets(); n = name; dump = sorted(glob.glob('%s/hubs_lists_%s_*.bin' % (RAW, n)))[-1]
    ids = np.fromfile(dump, np.int32).reshape(-1, K); P, Q, td2 = k3.truth(n)
    ok = ((ids >= 0) & (ids < len(P))).all(1); ii = np.clip(ids, 0, len(P) - 1)
    s = np.sort(ii.astype(np.int64), 1); ok &= (s[:, 1:] != s[:, :-1]).all(1)
    x = P[ii].astype(np.float64) - Q[:, None, :]; dd = np.sort((x ** 2).sum(2), 1)
    ok &= (np.abs(dd - td2) <= 1e-5 * td2 + 1e-15).all(1)
    print('hubs %s: %d of %d queries not the exact 16 nearest' % (n, int((~ok).sum()), len(ok)), flush=True)


if __name__ == '__main__':
    c = sys.argv[1]
    if c in ('data', 'data_t', 'build', 'gate', 'first', 'hubs_build'): globals()[c]()
    else: globals()[c](*([sys.argv[2]] + [int(x) for x in sys.argv[3:]]))

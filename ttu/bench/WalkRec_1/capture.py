"""Capture the raw session words of every query (predictions: model/predictions_walkrec.md, Task 1). RTX 4090, GPU 1.
setup3's host driven resume path (--resume 80 --cands 1: one warp, 32 queries per launch, every session's 13 words logged). Stage 0 gate (wgate of SessExtra_1) must have passed for these builds.
Datasets: uni = F649's 40,960 point queries on uniform 1M points (+z, /dev/shm/sessx); porto = Porto 1M points (Gap_1 data, r 4.29e-6) and its first 65,536 file queries, +x (rehost rule).
Raw json per launch goes to notes/tethys/walkrec/<set>/ (timestamped name, never overwritten); a compact file words_<set>.npz (flat uint32 words, per query offsets) is written beside the tree dump.

    capture.py data porto | gas SET | smoke SET | all SET [START]      (stop at the first fault, hang, unfinished lane or session limit)"""
import importlib.util, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('sx', os.path.join(HERE, '..', 'SessExtra_1', 'run.py')); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
C, L = S.C, S.L
TOP = '/dev/shm/walkrec'; RAWTOP = os.environ.get('WALKREC_RAW', os.path.expanduser('~/eoss/notes/tethys/walkrec'))
PORTO_R = 4.290468041290296e-06


def conf(name):
    if name == 'uni':
        return dict(scene=L.SCENE, rays=S.TOP + '/pool.rays', n=40960)
    if name.startswith('s'):   # small OptiX trees of N points (node entry format study)
        N = int(name[1:]); return dict(scene='pts:%s/%s.f32:%r' % (TOP, name, float(np.float32(0.0134 * (1e6 / N) ** (1 / 3)))), rays=TOP + '/%s.rays' % name, n=64)
    return dict(scene='pts:%s/porto.f32:%r' % (TOP, float(np.float32(PORTO_R))), rays=TOP + '/porto.rays', n=65536)


def data_porto():
    os.makedirs(TOP, exist_ok=True)
    P = np.loadtxt('/dev/shm/rgap/pts_porto.csv', delimiter=',', dtype=np.float64).astype('<f4')
    Q = np.loadtxt('/dev/shm/rgap/q_porto_file.csv', delimiter=',', dtype=np.float64).astype('<f4')
    assert P.shape == (1000000, 3) and Q.shape[0] == 65536 and Q.shape[1] == 3, (P.shape, Q.shape)
    P.tofile(TOP + '/porto.f32')
    a = np.zeros((len(Q), 8), '<f4'); a[:, :3] = Q; a[:, 4] = 1.0; a[:, 7] = 1e-16   # +x, tmin 0, tmax 1e-16 (as rays_of with the direction on x)
    a.tofile(TOP + '/porto.rays')
    print('porto points', P.shape, 'queries', Q.shape, flush=True)


def data_small(N):
    os.makedirs(TOP, exist_ok=True); P = np.random.default_rng(11).random((N, 3)).astype('<f4'); P.tofile('%s/s%d.f32' % (TOP, N))
    a = np.zeros((64, 8), '<f4'); a[:, :3] = P[:64]; a[:, 6] = 1.0; a[:, 7] = 1e-16; a.tofile('%s/s%d.rays' % (TOP, N)); print('small', N, flush=True)


def gas(name):
    """stage 0 run with no TTU: dumps OptiX's GAS to a private file (never committed)"""
    c = conf(name); os.makedirs(TOP, exist_ok=True); os.makedirs(RAWTOP + '/' + name, exist_ok=True)
    out = '%s/%s/gas_dump_%s.json' % (RAWTOP, name, C.stamp()); f = '%s/gas_%s.bin' % (TOP, name)
    if os.path.exists(f): sys.exit('exists ' + f)
    C.idle()
    r = np.tile(np.fromfile(c['rays'], '<f4').reshape(-1, 8), (16, 1))[:32 * 16]; rf = '%s/gasrays_%s.rays' % (TOP, name); r.tofile(rf)
    p = subprocess.run([C.VENV, S.WRAP, S.wbin(0), 'file:' + rf, 'zero', out, '--scene', c['scene'], '--aabb', '--warps', '16', '--no-ttu', '--dump-gas', f],
                       capture_output=True, text=True, env=L.env(1.0), timeout=120)
    if p.returncode or 'exit 0' not in p.stdout: sys.exit('STOP gas\n' + p.stdout[-2000:] + p.stderr[-1500:])
    print('gas', name, os.path.getsize(f), 'bytes', flush=True)


def chunk(name, i, rays, c):
    f = '%s/chunk_%s_%d.rays' % (TOP, name, i); rays[i * 32:(i + 1) * 32].tofile(f)
    C.idle()
    out = '%s/%s/c%05d_%s.json' % (RAWTOP, name, i, C.stamp())
    p = subprocess.run([C.VENV, S.WRAP, S.wbin(1), 'file:' + f, 'zero', out, '--scene', c['scene'], '--aabb', '--warps', '1', '--resume', '80', '--cands', '1'],
                       capture_output=True, text=True, env=L.env(1.0), timeout=120)
    os.remove(f)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP chunk %d %s:\n%s\n%s' % (i, out, p.stdout[-2500:], p.stderr[-1500:]))
    j = json.load(open(out))
    if j['cands_status'] != 'no error' or not j['cands'][0]['finished'] or j['cand_stride'] != 13 or j['ttu_status'] != 'no error': sys.exit('STOP chunk %d unfinished %s' % (i, out))
    return j['cands'][0]['lanes'], [len(w) // 13 for w in j['cands'][0]['lanes']], out, int(j['gas'], 16)


def run(name, start, stop):
    c = conf(name); rays = np.fromfile(c['rays'], '<f4').reshape(-1, 8)[:c['n']]; assert len(rays) % 32 == 0
    os.makedirs(RAWTOP + '/' + name, exist_ok=True)
    words, ses, gases = [], [], []
    n = len(rays) // 32 if stop is None else stop
    for i in range(start, n):
        lanes, lq, out, g = chunk(name, i, rays, c)
        for k, w in enumerate(lanes):
            if len(w) % 13 or len(w) // 13 != lq[k]: sys.exit('STOP chunk %d lane %d: %d words, %d sessions' % (i, k, len(w), lq[k]))
            words.append(np.array(w, np.uint32)); ses.append(lq[k]); gases.append(g)
        if i % 100 == 0: print('chunk', i, 'of', n, 'sessions mean %.2f' % np.mean(ses), flush=True)
    off = np.concatenate([[0], np.cumsum([len(w) for w in words])])
    f = '%s/words_%s_%d_%d_%s.npz' % (TOP, name, start, n, C.stamp())
    np.savez_compressed(f, words=np.concatenate(words), off=off, ses=np.array(ses), gas=np.array(gases, np.uint64))
    print('saved', f, 'queries', len(words), flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'data': data_porto()
    elif a == 'datasmall': data_small(int(sys.argv[2]))
    elif a == 'gas': gas(sys.argv[2])
    elif a == 'smoke': run(sys.argv[2], 0, 2)
    else: run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0, int(sys.argv[4]) if len(sys.argv) > 4 else None)

"""Zero length rays: does the offered set depend on direction? (predictions model/next5/predictions.md). OptiX only, GPU 1, raw /dev/shm/dir.   run.py build | go"""
import json, os, subprocess, sys, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(HERE + '/../../..')
sys.path.insert(0, HERE + '/../Base_1')
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
TOP = '/dev/shm/dir'
DT = np.dtype([('n', '<u4', 3), ('pad', '<u4'), ('h', '<u8', 3), ('nk', '<u4', 2), ('hk', '<u8', 2)])


def build():
    os.makedirs(TOP, exist_ok=True)
    nv = B.HOME + '/opt/cuda-12.8/bin/nvcc'; inc = ['-I' + B.HOME + '/optix_sdk/include', '-I' + HERE]
    subprocess.run([nv, '-O2', '-arch=sm_89', '-ptx'] + inc + ['-o', TOP + '/dir_dev.ptx', HERE + '/dir_dev.cu'], check=True)
    subprocess.run([nv, '-O2'] + inc + ['-o', TOP + '/dir', HERE + '/dir.cpp', '-ldl'], check=True)
    print('built')


def points(name):
    path = dict(uni1m='/dev/shm/priorfix/uni1m.csv', porto1m='/dev/shm/boxcost/porto1m.csv')[name]
    if not os.path.exists(path):
        assert name == 'uni1m'; path = TOP + '/uni1m.csv'
        np.savetxt(path, np.random.default_rng(11).random((1000000, 3)).astype(np.float32), fmt='%.9g', delimiter=',')
    return np.loadtxt(path, delimiter=',').astype(np.float32)


def go():
    P = json.load(open(ROOT + '/model/diag/fair_prep.json')); res = {}
    stamp = time.strftime('%Y%m%dT%H%M%S')
    for name in ('uni1m', 'porto1m'):
        X = points(name); f4 = '%s/%s_%s.f4' % (TOP, name, stamp); np.column_stack([X, np.zeros(len(X), np.float32)]).astype(np.float32).tofile(f4)
        T = cKDTree(X.astype(np.float64))
        for K in (5, 50):
            r = float(np.float32(P[name]['r99'][str(K)])); pre = '%s/%s_K%d_%s' % (TOP, name, K, stamp)
            B.idle_check()
            x = B.run([TOP + '/dir', TOP + '/dir_dev.ptx', f4, str(len(X)), repr(r), pre], TOP, B.env(), 600)
            assert x['rc'] == 0, x['stdout'][-1000:] + x['stderr'][-2000:]
            D = [np.fromfile('%s_d%d.bin' % (pre, i), DT) for i in range(5)]
            assert all(len(d) == len(X) for d in D)
            # control: CPU count of points whose box holds the query, on a sample
            R = np.float32(r); idx = np.random.default_rng(3).choice(len(X), 500, replace=False); bad = 0
            for q in idx:
                c = X[T.query_ball_point(X[q].astype(np.float64), r * 1.001 + 4 * float(np.spacing(np.abs(X).max())), p=np.inf)]
                bad += int(np.all((X[q] >= c - R) & (X[q] <= c + R), 1).sum()) != int(D[0]['n'][q, 1])
            diff = lambda a, b, key, j: (a[key][:, j] != b[key][:, j])
            row = dict(r=r, cpu_mismatch=bad, repeat_same=bool(np.array_equal(D[0], D[4])))
            for j, lab in enumerate(('offered', 'in_box', 'within_r')):
                row[lab] = dict(any=int(np.logical_or.reduce([diff(D[0], D[i], 'h', j) | diff(D[0], D[i], 'n', j) for i in (1, 2, 3)]).sum()),
                                vs_x=[int((diff(D[0], D[i], 'h', j) | diff(D[0], D[i], 'n', j)).sum()) for i in (1, 2, 3)],
                                mean_n=[float(D[i]['n'][:, j].mean()) for i in range(4)])
            for j, k in enumerate((5, 50)):
                row['list%d' % k] = dict(any=int(np.logical_or.reduce([diff(D[0], D[i], 'hk', j) for i in (1, 2, 3)]).sum()),
                                         vs_x=[int(diff(D[0], D[i], 'hk', j).sum()) for i in (1, 2, 3)],
                                         done_changes=int(np.logical_or.reduce([(D[0]['nk'][:, j] >= k) != (D[i]['nk'][:, j] >= k) for i in (1, 2, 3)]).sum()))
            row['outside_box_offered'] = [int((D[i]['n'][:, 0] - D[i]['n'][:, 1]).sum()) for i in range(4)]
            res['%s_K%d' % (name, K)] = row
            print(name, K, json.dumps(row), flush=True)
        os.remove(f4)
    with open('%s/result_%s.json' % (TOP, stamp), 'x') as fo:
        json.dump(res, fo)


if __name__ == '__main__':
    dict(build=build, go=go)[sys.argv[1]]()

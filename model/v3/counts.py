"""Replayed node, leaf slot and callback counts per query for RTNN's own tree. Builds the tree with RTNN's dump build (OptiX only, nothing timed; the process is stopped through its own handle once
the dump is complete), walks it on the CPU (walk.cpp), deletes the dump. usage: python3 counts.py RTNN_BIN WALK_BIN DATAFILE RADIUS GPU -> one JSON line."""
import os, sys, json, time, shutil, subprocess, tempfile
import numpy as np
def counts(exe, walk, data, r, gpu='1', nsample=20000):
    if subprocess.run(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(): sys.exit('GPU busy')
    d = tempfile.mkdtemp(prefix='v3dump_', dir='/dev/shm')
    n = sum(1 for l in open(data) if l.strip())
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu, RTNN_DRAM_GB='11.5958', RTNN_DUMP=d,
               LD_LIBRARY_PATH=os.path.expanduser('~/opt/nvoptix-580.178.04') + ':' + os.path.expanduser('~/opt/cuda-12.8/lib64'))
    try:
        p = subprocess.Popen([exe, '-f', data, '-sm', 'knn', '-r', repr(r), '-k', '50', '-p', '0', '-s', '0', '-m', '0', '-d', '0'], cwd=os.path.dirname(exe), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        f = d + '/rays0.bin'; t0 = time.time()
        while time.time() - t0 < 600:
            if os.path.exists(f) and os.path.getsize(f) >= n * 32: break
            if p.poll() is not None: break
            time.sleep(0.05)
        p.kill(); p.wait()
        assert os.path.getsize(f) >= n * 32, 'dump incomplete'
        P = np.fromfile(d + '/points.bin', np.float32).reshape(-1, 3); assert len(P) == n
        assert abs(float(open(d + '/aabb_radius0.txt').read().split()[0]) / r - 1) < 1e-5
        src = np.array(open(data).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32)
        key = lambda a: a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))].tobytes(); assert key(P) == key(src), 'RTNN did not build the file'
        S = src[np.random.default_rng(15).choice(n, min(nsample, n), replace=False)]; S.tofile(d + '/q.f32')
        out = subprocess.run([walk, d + '/gas0.bin', d + '/q.f32'], capture_output=True, text=True, check=True).stdout.split('\n')
        nn, primsum = (int(x) for x in out[0].split())
        a = np.array([l.split() for l in out[1:] if l], np.int64)
        return dict(rows=n, nodes_in_tree=nn, primsum=primsum, n_mean=float(a[:, 0].mean()), l_mean=float(a[:, 1].mean()), q_mean=float(a[:, 2].mean()), nl_max=int((a[:, 0] + a[:, 1]).max()))
    finally:
        shutil.rmtree(d, ignore_errors=True)
if __name__ == '__main__':
    print(json.dumps(counts(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5])))

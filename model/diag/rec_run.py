"""Recorder runs for the miss diagnosis (RTNN knn mode, OptiX only, no TTU code, tethys). Per cell: intersection program calls per launch index and, per warp, the number of callbacks entered with p active lanes.
Raw files in notes/diag600/raw (private, mode x, gzip). Usage: python3 model/diag/rec_run.py PREP.json DATADIR BUILDDIR GPU [dataset ...]"""
import sys, os, json, gzip, subprocess, time, glob
import numpy as np
prep, D, B, GPU = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4]
H = os.path.expanduser('~/eoss'); RAW = H + '/notes/diag600/raw'; TS = time.strftime('%Y%m%dT%H%M%S'); S = os.path.dirname(B)
env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=GPU, RTNN_DRAM_GB='11.5958', CB_OFF='1', LHNOTIME='1',
           LD_LIBRARY_PATH=os.path.expanduser('~/opt/nvoptix-580.178.04') + ':' + os.path.expanduser('~/opt/cuda-12.8/lib64'))
def put(path, arr):
    with gzip.open(path, 'xb', compresslevel=4) as f: f.write(arr.tobytes())
for ds in (sys.argv[5:] or list(prep)):
    for K in (5, 50, 128):
        if subprocess.run(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip():
            sys.exit('GPU %s busy, stop' % GPU)
        tag = '%s_k%d_%s' % (ds, K, TS); rec = '%s/rec_%s.bin' % (S, tag); lh = '%s/lh_%s' % (S, tag); r = prep[ds]['r99'][str(K)]
        t0 = time.time()
        p = subprocess.run(['%s/build_k%d/bin/optixNSearch' % (B, K), '-f', D + '/' + prep[ds]['file'], '-sm', 'knn', '-r', repr(r), '-k', str(K), '-p', '0', '-s', '0', '-m', '0', '-d', '0'],
                           env=dict(env, RTNN_REC=rec, LHOUT=lh), capture_output=True, text=True, timeout=900)
        with open('%s/out_%s.txt' % (RAW, tag), 'x') as f: f.write(p.stdout + p.stderr)
        ok = p.returncode == 0 and os.path.exists(rec) and os.path.exists(lh + '_b0.bin') and not os.path.exists(lh + '_b1.bin')
        if not ok: sys.exit('FAILED %s rc %d: %s' % (tag, p.returncode, (p.stdout + p.stderr)[-1500:]))
        c = np.fromfile(rec, np.uint32); h = np.fromfile(lh + '_b0.bin', np.uint64).reshape(-1, 136)[:, 1:33]
        tot = int((h * np.arange(1, 33, dtype=np.uint64)).sum())
        put('%s/cnt_%s.u32.gz' % (RAW, tag), c); put('%s/lanes_%s.u64x32.gz' % (RAW, tag), h.copy())
        os.remove(rec); os.remove(lh + '_b0.bin')
        print('%-18s K %3d queries %d calls/query %.1f lane sum check %s mean lanes %.2f (%.0f s)' % (ds, K, len(c), c.mean(), 'ok' if tot == int(c.sum(dtype=np.int64)) else 'DIFF %d %d' % (tot, c.sum(dtype=np.int64)), tot / h.sum(), time.time() - t0), flush=True)

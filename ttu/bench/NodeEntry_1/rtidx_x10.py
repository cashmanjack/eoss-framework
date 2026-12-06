"""Task 3: RTIndeX baseline (2^22 keys, 2^22 point probes, triangles, shuffled build and probe order, compaction), 10 runs of the built binary, GPU 1 only.
    rtidx_x10.py BIN OUTDIR     raw stdout of every run to OUTDIR/run_<k>_<stamp>.csv (never overwritten); prints median and spread"""
import os, re, statistics, subprocess, sys, time
bin_, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1', LD_LIBRARY_PATH=os.path.expanduser('~/opt/nvoptix-580.178.04') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
rows = []
for k in range(10):
    g = subprocess.run(['nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    if g: sys.exit('GPU 1 busy: ' + g)
    f = '%s/run_%d_%s.csv' % (out, k, time.strftime('%Y%m%dT%H%M%S'))
    with open(f, 'x') as fh: p = subprocess.run([bin_], stdout=fh, stderr=subprocess.PIPE, text=True, env=env, timeout=120)
    if p.returncode: sys.exit('run %d failed: %s' % (k, p.stderr[-800:]))
    t = open(f).read(); v = {m.group(1): float(m.group(2)) for m in re.finditer(r'(\w+)=([0-9.eE+-]+)', t)}
    rows.append(v); print(k, {x: v[x] for x in ('total_probe_time_ms', 'build_time_ms', 'compact_time_ms', 'final_size') if x in v}, flush=True)
for key in ('total_probe_time_ms', 'build_time_ms', 'convert_build_compact_time_ms', 'compact_time_ms', 'uncompacted_size', 'final_size'):
    xs = [r[key] for r in rows if key in r]
    if xs: print('%-32s median %.4g  min %.4g  max %.4g  max/min %.3f  (n=%d)' % (key, statistics.median(xs), min(xs), max(xs), max(xs) / min(xs) if min(xs) else float('nan'), len(xs)))

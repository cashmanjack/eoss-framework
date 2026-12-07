"""F802 base cost microbenchmark runner (5090, pc14). OptiX only, no TTU code. Predictions: model/predictions_5090_batch11.md part 2.
Needs /dev/shm/sp1/{sphere, sphere_stub_dev.ptx, sphere_stubcnt_dev.ptx} (build: see notes). run_base_pc14.py WORK [count|sat]
gpucheck before every process, timeout -k 2 30, stop at the first failure, raw files WORK/<tag>_<TS>.json opened with mode x by the host."""
import os, subprocess, sys, time
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID')
GC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'notes', 'pc14_gpucheck.sh')
W = sys.argv[1]; WHICH = sys.argv[2]; os.makedirs(W, exist_ok=True); TS = time.strftime('%Y%m%dT%H%M%S'); D = '/dev/shm/sp1'
ARMS = {'bhit': ['scene=line', 'N=1', 'off=0.9'], 'bmiss': ['scene=line', 'N=1', 'off=3'], 'shit': ['scene=line', 'N=16', 'off=0.9'], 'smiss': ['scene=line', 'N=16', 'off=3'], 'rand': ['N=1024']}
SIZES = (32, 1024, 32768, 1048576, 4194304)
def run(tag, ptx, args):
    out = '%s/%s_%s.json' % (W, tag, TS); assert not os.path.exists(out)
    if subprocess.run(['bash', GC], capture_output=True).returncode: sys.exit('GPU busy (pc14_gpucheck)')
    p = subprocess.run(['timeout', '-k', '2', '30', D + '/sphere', D + '/' + ptx, out, 'kind=custom', 'r=0.05', 'jit=0.05'] + args, env=ENV, capture_output=True, text=True)
    print(tag, 'rc', p.returncode, p.stdout.strip()[-50:], p.stderr[-300:], flush=True)
    if p.returncode: sys.exit('STOP')
if WHICH == 'count':   # candidate calls and hits per ray (count build), 4096 rays
    for a, v in ARMS.items(): run('count_%s' % a, 'sphere_stubcnt_dev.ptx', v + ['verify=%s/count_%s_%s.bin' % (W, a, TS), 'nver=4096'])
if WHICH == 'sat':
    ids = '%s/ids_%s.txt' % (W, TS); open(ids, 'w').write('7\n')
    for n in SIZES:
        for a, v in ARMS.items():
            run('sat_%s_n%d' % (a, n), 'sphere_stub_dev.ptx', v + ['verify=%s/sat_%s_n%d_%s.bin' % (W, a, n, TS), 'nver=4096', 'sat=%d' % n, 'reps=10', 'ncal=3'] + (['warp=' + ids, 'wreps=12'] if n == SIZES[-1] else []))

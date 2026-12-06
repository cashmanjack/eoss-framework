"""Non DUAL dualgo session (Jack's approval 2026-12-06: edit registered by its exact sha256): stage 0 gate (hit and miss ray, one warp), then control (DUAL, dualgo) and the non DUAL build, hit then miss, one warp each.
    nondual.py gate | run      stops at the first fault, hang or refusal"""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'TPCShare')); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'config'))
import common as C, stagegate
D = '/dev/shm/nondual'; WRAP = os.path.join(C.S3, 'run.py'); RAW = os.path.expanduser('~/eoss/notes/tethys/nondual')
VAR = {'hit': ('tri1', '/dev/shm/sessx/var_hit.rays'), 'miss': ('par:1024:s', '/dev/shm/sessx/var_miss.rays')}
def st(): return time.strftime('%Y%m%dT%H%M%S') + '_%d' % (time.time_ns() % 10**6)
def args(c, out): return ['file:' + VAR[c][1], 'zero', out, '--scene', VAR[c][0], '--warps', '1', '--gopaque']
os.makedirs(RAW, exist_ok=True); env = dict(C.ENV, TTU_GPU='1')
if sys.argv[1] == 'gate':
    for s1 in ('dgc_s1', 'dgc_nd_s1'):
        n = stagegate.suite(D + '/' + s1, [(D + '/dgc_s0', args(c, '%s/g0_%s_%s.json' % (RAW, c, st()))) for c in VAR], WRAP, env=env); print('stage 0 passed', s1, n, 'cases', flush=True)
else:
    for s1 in ('dgc_s1', 'dgc_nd_s1'):
        for c in VAR:
            C.idle(); out = '%s/%s_%s_%s.json' % (RAW, s1, c, st())
            p = subprocess.run([C.VENV, WRAP, D + '/' + s1] + args(c, out), capture_output=True, text=True, env=env, timeout=120)
            print(s1, c, 'rc', p.returncode, [l for l in p.stdout.splitlines() if 'exit' in l or 'error' in l or 'cycles' in l.lower()][:6], flush=True)
            if p.returncode or 'exit 0' not in p.stdout: print(p.stdout[-1500:], p.stderr[-800:]); sys.exit('STOP ' + out)
            j = json.load(open(out)); print('   ref lane0', j['ref'][0], '\n   out lane0', j['out'][0][:24], flush=True)

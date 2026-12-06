"""Part A of predictions_nodeentry.md: small OptiX trees, session words AND the GAS dump from the SAME process (stage 1 run with --dump-gas).
Stage 0 gate (SessExtra_1 wgate) must have passed for the words build. One warp, 32 queries per launch, setup3 --resume 80 --cands 1.
    samegas.py SET [CHUNK]      SET s100 | s1000 | s10000 | s100000      (stops at the first fault, hang or unfinished lane)"""
import importlib.util, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('cap', os.path.join(HERE, '..', 'WalkRec_1', 'capture.py')); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
S, C, L = K.S, K.C, K.L
OUT = '/dev/shm/nodeentry'; RAWTOP = os.path.expanduser('~/eoss/notes/tethys/nodeentry')
name = sys.argv[1]; ci = int(sys.argv[2]) if len(sys.argv) > 2 else 0
os.makedirs(OUT, exist_ok=True); os.makedirs(RAWTOP, exist_ok=True)
c = K.conf(name); rays = np.fromfile(c['rays'], '<f4').reshape(-1, 8)[:c['n']]
tag = C.stamp()
rf = '%s/q_%s_%s.rays' % (OUT, name, tag); rays[ci * 32:(ci + 1) * 32].tofile(rf)
out = '%s/same_%s_c%d_%s.json' % (RAWTOP, name, ci, tag); gf = '%s/same_%s_c%d_%s.gas' % (OUT, name, ci, tag)
C.idle()
p = subprocess.run([C.VENV, S.WRAP, S.wbin(1), 'file:' + rf, 'zero', out, '--scene', c['scene'], '--aabb', '--warps', '1', '--resume', '80', '--cands', '1', '--dump-gas', gf],
                   capture_output=True, text=True, env=L.env(1.0), timeout=120)
if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s\n%s\n%s' % (out, p.stdout[-2500:], p.stderr[-1500:]))
j = json.load(open(out))
if j['cands_status'] != 'no error' or not j['cands'][0]['finished'] or j['ttu_status'] != 'no error': sys.exit('STOP unfinished ' + out)
print('ok', name, 'chunk', ci, out, gf, os.path.getsize(gf), flush=True)

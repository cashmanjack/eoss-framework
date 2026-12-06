"""Stage 0 gate for the Trav_sem hand tree build (flag none) and the smallest stage 1 runs with --cands (node entry format study).
    trav_gate.py gate | run TREE...      (stops at the first failure)"""
import importlib.util, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('ts', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'config')); import stagegate
RAW = os.path.expanduser('~/eoss/notes/tethys/travnode'); GATE = ['n01', 'n04', 'depth2', 'depth3', 'wide3']
def st(): return time.strftime('%Y%m%dT%H%M%S') + '_%d' % (time.time_ns() % 10**6)
if sys.argv[1] == 'gate':
    cases = [(T.TOP + '/none/setup3_s0', ['file:' + T.TOP + '/rays.bin', 'zero', '%s/g0_%s_%s.json' % (RAW, n, st()), '--scene', T.SCENE, '--aabb', '--warps', '1', '--gas-patch', T.patch(n)]) for n in GATE]
    print('stage 0 passed', stagegate.suite(T.TOP + '/none/setup3_s1', cases, os.path.join(T.S3, 'run.py'), env=T.ENV), 'cases')
else:
    T.stage1(RAW, 'none', 1, sys.argv[2:])

"""Task 2 GPU part: OptiX and our unit on a reordered tree, candidate sets for 1,000 queries (the points of s1000, +z, zero length), 32 queries per launch, one warp.
Patches from reorder.py (made from a dump of the same scene; the host checks root and record offsets). No timing.
    sameset.py gate PATCH...        stage 0 gate: the 4 SessExtra_1 gate cases + every patch with the stage 0 binary (OptiX only)
    sameset.py run ORDER PATCH      stage 1: 32 launches (1,024 queries = 1,000 points + 24 repeated); stops at the first fault, hang or unfinished lane
    sameset.py cmp ORDER            CPU: the saved launches against OptiX's call log and against the CPU walks of the old and new slot order"""
import glob, importlib.util, json, os, struct, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('cap', os.path.join(HERE, '..', 'WalkRec_1', 'capture.py')); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
S, C, L = K.S, K.C, K.L
OUT = '/dev/shm/nodeentry'; RAW = os.path.expanduser('~/eoss/notes/tethys/nodeentry/order')
SCENE = K.conf('s1000')['scene']
sys.path.insert(0, HERE)


def queries():
    P = np.fromfile('/dev/shm/walkrec/s1000.f32', '<f4').reshape(-1, 3); Q = np.concatenate([P, P[:24]]); a = np.zeros((len(Q), 8), '<f4'); a[:, :3] = Q; a[:, 6] = 1.0; a[:, 7] = 1e-16
    return a


def gate(patches):
    cases = []
    sel = np.arange(32 * S.WARPS)
    for case in L.VAR:
        cases.append((S.wbin(0), ['file:' + L.varfile(case), 'zero', '%s/ws0_%s_%s.json' % (S.RAW, case, C.stamp())] + ['--scene', L.VAR[case][0], '--warps', '1', '--gopaque']))
    cases.append((S.wbin(0), ['file:' + S.chunk_file(sel), 'zero', '%s/ws0_box_%s.json' % (S.RAW, C.stamp())] + S.scene_args() + ['--warps', str(S.WARPS), '--resume', '80']))
    cases.append((S.wbin(0), ['file:' + S.chunk_file(sel[:32]), 'zero', '%s/ws0_box1_%s.json' % (S.RAW, C.stamp())] + S.scene_args() + ['--warps', '1', '--resume', '80', '--cands', '1']))
    os.makedirs(RAW, exist_ok=True); q = queries(); qf = OUT + '/q1000.rays'
    if not os.path.exists(qf): q.tofile(qf)
    for p in patches:
        cases.append((S.wbin(0), ['file:' + qf, 'zero', '%s/g0_%s_%s.json' % (RAW, os.path.basename(p), C.stamp()), '--scene', SCENE, '--aabb', '--warps', '1', '--gas-patch', p]))
    print('stage 0 passed', S.stagegate.suite(S.wbin(1), cases, S.WRAP, env=L.env(1.0)), 'cases', flush=True)


def run(order, patch):
    os.makedirs(RAW, exist_ok=True); q = queries()
    for ci in range(32):
        rf = '%s/qo_%s_%d.rays' % (OUT, order, ci); q[ci * 32:(ci + 1) * 32].tofile(rf)
        C.idle(); out = '%s/o_%s_c%02d_%s.json' % (RAW, order, ci, C.stamp())
        p = subprocess.run([C.VENV, S.WRAP, S.wbin(1), 'file:' + rf, 'zero', out, '--scene', SCENE, '--aabb', '--warps', '1', '--resume', '80', '--cands', '1', '--gas-patch', patch],
                           capture_output=True, text=True, env=L.env(1.0), timeout=120)
        os.remove(rf)
        if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s\n%s\n%s' % (out, p.stdout[-2500:], p.stderr[-1500:]))
        j = json.load(open(out))
        if j['cands_status'] != 'no error' or not j['cands'][0]['finished'] or j['ttu_status'] != 'no error': sys.exit('STOP unfinished ' + out)
        if ci % 8 == 0: print(order, 'launch', ci, flush=True)
    print('done', order, flush=True)


def cmp(order):
    import reorder as R
    d = open(sorted(glob.glob(OUT + '/same_s1000_c0_*.gas'))[-1], 'rb').read() if not glob.glob(OUT + '/dump_s1000.gas') else open(OUT + '/dump_s1000.gas', 'rb').read()
    patch = open('%s/patch/s1000_%s.patch' % (OUT, order), 'rb').read(); T0 = R.parse(d); T1 = R.parse(R.image_of(d, patch))
    recs = [struct.unpack_from('<I', patch, 20 + 128 * struct.unpack_from('<I', patch, 12)[0] + 8 * i)[0] for i in range(struct.unpack_from('<I', patch, 16)[0])]
    P = np.fromfile('/dev/shm/walkrec/s1000.f32', '<f4').reshape(-1, 3).astype(np.float64); Pq = np.concatenate([P, P[:24]])
    old = R.walk_points(T0, Pq[:1000]); new = R.walk_points(T1, Pq[:1000])
    tot = dict(q=0, unit_eq_optix_set=0, unit_eq_new_cpu=0, unit_eq_old_cpu=0, unit_new_superset=0, optix_eq_new_cpu_set=0, unit_minus_extras_eq_new_cpu_order=0); sess = 0
    for f in sorted(glob.glob('%s/o_%s_c*_*.json' % (RAW, order))):
        j = json.load(open(f)); ci = int(f.split('_c')[-1][:2]); gas = int(j['gas'], 16); rec_off = T0['rec_off']
        for lane in range(32):
            qi = ci * 32 + lane
            if qi >= 1000: continue
            w = j['cands'][0]['lanes'][lane]; got = []
            for i in range(0, len(w), 13):
                a = w[i:i + 13]; sess += 1
                if a[0]:
                    o = ((((a[4] << 32) | a[3]) * 8) - gas - rec_off) // 8; got += recs[o:o + (a[2] & 63)]
            opt = j['islog'][lane][1:]
            tot['q'] += 1; tot['unit_eq_optix_set'] += sorted(got) == sorted(opt); tot['unit_eq_new_cpu'] += got == new[qi]; tot['unit_eq_old_cpu'] += got == old[qi]
            tot['unit_new_superset'] += set(new[qi]) <= set(got); tot['unit_minus_extras_eq_new_cpu_order'] += [x for x in got if x in set(new[qi])] == new[qi]; tot['optix_eq_new_cpu_set'] += sorted(opt) == sorted(new[qi])
    print(order, tot, 'sessions', sess)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'gate': gate(sys.argv[2:])
    elif a == 'run': run(sys.argv[2], sys.argv[3])
    else: cmp(sys.argv[2])

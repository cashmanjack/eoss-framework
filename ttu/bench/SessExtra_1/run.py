"""Extra sessions per ray (predictions: model/predictions_sessextra.md). F649's tree and queries (uniform 1M points, K 5 boxes, 40,960 point queries, +z), RTX 4090 GPU 1.
Reuses LeafSlot_1 (same build recipe, same pool) with its own work and raw directories. Adds a plain build ("words": OptiX's group copy, one session per round driven by the host,
tmax unchanged, no commit) whose runs log per lane the sessions, the answers and OptiX's intersection call log.

    run.py build | pool | gate | variants | loopses | wbuild | wgate | wfirst | wall | wcands IDX...      (stop at the first fault, hang or wrong result)"""
import importlib.util, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('ls', os.path.join(HERE, '..', 'LeafSlot_1', 'run.py')); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
C, stagegate = L.C, L.stagegate
TOP = '/dev/shm/sessx'; RAW = os.path.expanduser('~/eoss/notes/tethys/sessx')
L.TOP = TOP; L.BOX = TOP + '/box'; L.TRI = TOP + '/tri'; L.RAW = RAW; L.SCENE = 'pts:%s/uni1m.f32:%r' % (TOP, L.RAD)
BOX = L.BOX; WRAP = L.WRAP
WARPS = 16


def wbin(stage): return '%s/words_s%d' % (BOX, stage)


def wbuild():
    host = BOX + '/setup3'
    for stage in (0, 1):
        out = wbin(stage)
        p = subprocess.run([C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', host, '--out', out], capture_output=True, text=True, env=C.ENV)
        if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
        c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('words stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def chunk_file(idx):
    """rays of the pool queries idx (array of pool indices), as a ray file; padded with the first query to a multiple of 32"""
    q = np.fromfile(TOP + '/pool.rays', '<f4').reshape(-1, 8)[idx]
    f = '%s/chunk_%s.rays' % (TOP, C.stamp()); q.astype('<f4').tofile(f); return f


def scene_args(): return ['--scene', L.SCENE, '--aabb']


def wgate():
    n = 0
    cases = []
    for case in L.VAR:    # hit and miss on the triangle scenes (this build, stage 0), one warp
        cases.append((wbin(0), ['file:' + L.varfile(case), 'zero', '%s/ws0_%s_%s.json' % (RAW, case, C.stamp())] + ['--scene', L.VAR[case][0], '--warps', '1', '--gopaque']))
    sel = np.arange(32 * WARPS)
    cases.append((wbin(0), ['file:' + chunk_file(sel), 'zero', '%s/ws0_box_%s.json' % (RAW, C.stamp())] + scene_args() + ['--warps', str(WARPS), '--resume', '80']))
    cases.append((wbin(0), ['file:' + chunk_file(sel[:32]), 'zero', '%s/ws0_box1_%s.json' % (RAW, C.stamp())] + scene_args() + ['--warps', '1', '--resume', '80', '--cands', '1']))
    n = stagegate.suite(wbin(1), cases, WRAP, env=L.env(1.0))
    print('stage 0 passed words', n, 'cases', flush=True)


def wrun(idx, label, warps, extra):
    C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp())
    p = subprocess.run([C.VENV, WRAP, wbin(1), 'file:' + chunk_file(idx), 'zero', out] + scene_args() + ['--warps', str(warps)] + extra, capture_output=True, text=True, env=L.env(1.0), timeout=120)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    return json.load(open(out)), out


def wfirst():
    """smallest first: hit and miss on the triangle scenes (one warp), then 32 box queries one warp with the raw answer log, then 512 with 16 warps"""
    for case in L.VAR:
        C.idle()
        out = '%s/wfirst_%s_%s.json' % (RAW, case, C.stamp())
        p = subprocess.run([C.VENV, WRAP, wbin(1), 'file:' + L.varfile(case), 'zero', out, '--scene', L.VAR[case][0], '--warps', '1', '--gopaque'], capture_output=True, text=True, env=L.env(1.0), timeout=120)
        if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s\n%s' % (out, p.stdout[-3000:]))
        j = json.load(open(out)); r0 = j['ref'][0]; o = j['out'][0]
        print('words build', case, 'OptiX ref lane 0 hit', r0['hit'], 'ours R3', o[3], flush=True)
        if r0['hit'] != (1 if case == 'hit' else 0) or (case == 'hit' and not o[3]) or (case == 'miss' and o[3]): sys.exit('STOP words build %s: result differs from OptiX' % case)
    j, out = wrun(np.arange(32), 'wfirst_box32', 1, ['--resume', '80', '--cands', '1'])
    print('32 queries one warp:', j['cands_status'], 'finished', j['cands'][0]['finished'], 'sessions of lanes 0..7', [len(l) // 13 for l in j['cands'][0]['lanes'][:8]], flush=True)
    j, out = wrun(np.arange(32 * WARPS), 'wfirst_box512', WARPS, ['--resume', '80'])
    print('512 queries 16 warps:', j['resume_status'], 'lane_queries', j['lane_queries'][:8], flush=True)


def wall():
    ses, cands, ols = [], [], []
    n = 40960 // (32 * WARPS)
    for c in range(n):
        idx = np.arange(c * 32 * WARPS, (c + 1) * 32 * WARPS)
        j, out = wrun(idx, 'wall_%03d' % c, WARPS, ['--resume', '80'])
        if j['resume_status'] != 'no error' or min(j['lane_queries']) < 0: sys.exit('STOP unfinished lanes %s' % out)
        ses += j['lane_queries']; cands += j['cand_rec_off']; ols += [x for x in j['islog']]
        print('chunk', c, 'sessions mean %.2f' % np.mean(j['lane_queries']), flush=True)
    np.save(TOP + '/w_ses.npy', np.array(ses))
    json.dump(dict(cand_rec_off=cands, islog=ols), open('%s/w_all_%s.json' % (RAW, C.stamp()), 'x'))


def wcands(ids):
    ids = np.array([int(x) for x in ids]); assert len(ids) % 32 == 0
    for c in range(len(ids) // 32):
        j, out = wrun(ids[c * 32:(c + 1) * 32], 'wc_%s' % '_'.join(str(x) for x in ids[c * 32:c * 32 + 1]), 1, ['--resume', '80', '--cands', '1'])
        print('cands chunk', c, j['cands_status'], flush=True)


def loopses():
    x = L.box_run(1.0, 'ses_f1', 1)
    print('loop kernel f=1, one launch: sessions %.3f, leaf slots %.3f, equal %.3f, extra counts %s' % (x['sessions'], x['slots'], x['eq_l'], x['extra']), flush=True)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    a = sys.argv[1]
    if a == 'wcands': wcands(sys.argv[2:])
    elif a in ('build', 'pool', 'gate', 'variants'): getattr(L, a)()
    else: dict(loopses=loopses, wbuild=wbuild, wgate=wgate, wfirst=wfirst, wall=wall)[a]()

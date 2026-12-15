"""Q1 (2026-12-14, Cashman-laptop): one warp resume mapping runs on the SM75 IAS group against OptiX and a brute force CPU reference.

    q1_run.py OUTDIR BUILDDIR NAME RAYS K [host args ...]      (env: TTU_GPU, LAPTOP_TTU_APPROVED=jack_2026-12-14)

For one scene: stage 0 through the stage gate with the same arguments (marker for the stage 1 build), then one stage 1 launch chain (1 block, 1 warp,
at most K resumed sessions, setup3 --resume K), then the check. Raw files are timestamped and never overwritten. Exit 1 on the first failure of any kind.
Checks, every lane: all sessions ran and the lane finished (no pending words left), no unsupported answer kind, best hit bit equal to OptiX (t, u, v, face,
primitive; miss = no hit), and against the CPU (float64 Moller Trumbore over all triangles: hit or miss equal, t within 1e-5, primitive equal unless tied).
"""
import json, os, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
RUN = os.path.join(ROOT, 'ttu', 'harness', 'setup3', 'run.py')
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import stagegate  # noqa: E402

NONE = 0xffffffff
f32 = lambda u: struct.unpack('<f', struct.pack('<I', u & 0xffffffff))[0]


def cpu_closest(tris, ray, tmax=1e16):
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    o, d = np.array(ray[:3], float), np.array(ray[3:6], float)
    e1, e2 = b - a, c - a
    p = np.cross(d, e2); det = (e1 * p).sum(1)
    ok = det != 0; inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a; u = (s * p).sum(1) * inv
    q = np.cross(s, e1); v = (q * d).sum(1) * inv; t = (q * e2).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < tmax)
    if not hit.any(): return None, []
    tm = t[hit].min()
    return float(tm), [int(k) for k in np.nonzero(hit & (t <= tm * (1 + 1e-6)))[0]]


def check(path, tpath):
    j = json.load(open(path))
    tris = np.fromfile(tpath, dtype=np.float32).reshape(-1, 3, 3).astype(np.float64)
    res = {'lanes': 32, 'bad_optix': [], 'bad_cpu': [], 'unfinished': [], 'status': j.get('sm75_status'), 'unsupported': j.get('sm75_unsupported'),
           'ttu_status': j.get('ttu_status'), 'queries': j.get('sm75_queries'), 'ties': 0, 'optix_hits': 0}
    for i in range(32):
        r = j['ref'][i]; bt, bp, bu, bv, face = j['sm75_best'][i]
        if j['sm75_queries'][i] < 0: res['unfinished'].append(i)
        if r['hit']:
            res['optix_hits'] += 1
            ok = bt == int(r['t'], 16) and bu == int(r['u'], 16) and bv == int(r['v'], 16) and face == 1 - r['front'] and bp == r['prim']
        else:
            ok = bt == NONE
        if not ok: res['bad_optix'].append([i, r, j['sm75_best'][i]])
        tc, pc = cpu_closest(tris, j['lane_rays'][i])
        if tc is None: okc = bt == NONE
        else:
            okc = bt != NONE and abs(f32(bt) - tc) <= 1e-5 * max(1.0, tc) and bp in pc
            res['ties'] += len(pc) > 1
        if not okc: res['bad_cpu'].append([i, tc, pc[:4], j['sm75_best'][i]])
    res['ok'] = (not res['bad_optix'] and not res['bad_cpu'] and not res['unfinished'] and not res['unsupported'] and res['status'] == 'no error' and res['ttu_status'] == 'no error')
    return res


def main():
    outdir, bdir, name, rays, k = sys.argv[1:6]; extra = sys.argv[6:]
    os.makedirs(outdir, exist_ok=True)
    ts = time.strftime('%Y%m%dT%H%M%S'); base = os.path.join(os.path.abspath(outdir), '%s_%s' % (name, ts))
    s0, s1 = os.path.join(bdir, 'ias75_s0'), os.path.join(bdir, 'ias75_s1')
    # '{stage}' in a host argument becomes s0 / s1, so each process writes its own file (raw data is never overwritten)
    args = ['--ias', '--sm75', '--resume', k] + extra
    a0 = [a.replace('{stage}', base + '_s0') for a in args]; args = [a.replace('{stage}', base + '_s1') for a in args]
    print('%s: stage 0' % name, flush=True)
    stagegate.suite(s1, [(s0, [rays, 'zero', base + '_s0.json'] + a0)], RUN)
    out, tris = base + '_s1.json', base + '.tris'
    p = subprocess.run([sys.executable, RUN, s1, rays, 'zero', out] + args + ['--dump-tris', tris], capture_output=True, text=True, timeout=120)
    with open(base + '_stdout.txt', 'x') as f: f.write(p.stdout + '\n--- stderr\n' + p.stderr)
    if p.returncode or 'ttu_one: no error' not in p.stdout: sys.exit('STOP %s: run failed (exit %d), see %s_stdout.txt' % (name, p.returncode, base))
    res = check(out, tris)
    with open(base + '_check.json', 'x') as f: json.dump(res, f, indent=1)
    q = res['queries']
    print('%-24s %s | optix hits %d/32 | sessions min %d max %d | bad optix %d cpu %d unfinished %d unsupported %s ties %d' % (
        name, 'OK' if res['ok'] else 'FAILED', res['optix_hits'], min(map(abs, q)), max(map(abs, q)), len(res['bad_optix']), len(res['bad_cpu']), len(res['unfinished']), res['unsupported'], res['ties']))
    if not res['ok']: sys.exit('STOP at %s (see %s_check.json)' % (name, base))


if __name__ == '__main__':
    main()

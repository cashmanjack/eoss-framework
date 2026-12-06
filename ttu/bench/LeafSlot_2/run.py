"""Leaf slot cost on all SMs with the light loop kernel of F649 (predictions: model/predictions_sessextra.md, Task 2). RTX 4090 GPU 1.
F625's setup (all SMs, uniform 1M points, boxes point +- the K 5 radius, point queries +z, a fraction of the leaf slot boxes in reach, random and Morton order of the queries), but the kernel of F649:
--nocommit (candidates neither tested nor committed), one 16 byte record per ray, 20 warps per SM. Builds for NB blocks (NB = 2, 16, 128 = all SMs; one block per SM).
Reuses LeafSlot_1 and SessExtra_1 (same tree and GAS dumps in /dev/shm/sessx, written by SessExtra_1 pool).

    run.py build | data | gate | variants | go | report FILE      (stop at the first fault, hang or wrong result)"""
import importlib.util, json, os, shutil, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('ls', os.path.join(HERE, '..', 'LeafSlot_1', 'run.py')); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
C, stagegate, T = L.C, L.stagegate, L.T
SX = '/dev/shm/sessx'; TOP = '/dev/shm/leafslot3'; BOX = TOP + '/box'; TRI = TOP + '/tri'
RAW = os.path.expanduser('~/eoss/notes/tethys/leafslot3'); WRAP = L.WRAP
W, K, R, LN = 20, 64, 64, 640
NBS = (2, 16, 128)
FRACS = (1.0, 0.0, 0.5)
ORDERS = ('random', 'morton')
SCENE = 'pts:%s/uni1m.f32:%r' % (SX, L.RAD)
KINDS = {}
for nb in NBS: KINDS['nc%d' % nb] = (nb, ['--nocommit']); KINDS['b%d' % nb] = (nb, [])


def binp(d, kind, stage): return '%s/%s_s%d' % (d, kind, stage)


def build():
    os.makedirs(BOX); os.makedirs(TRI)
    for f in ('uni1m.f32', 'walk'):
        shutil.copy(SX + '/' + f, TOP + '/' + f)
    shutil.copy(SX + '/box/setup3', BOX + '/setup3'); shutil.copy(SX + '/box/setup3', TRI + '/setup3')
    for d in (BOX, TRI):
        shutil.copy(SX + '/box/setup3_dev.ptx' if d == BOX else SX + '/tri/setup3_dev.ptx', d + '/setup3_dev.ptx'); shutil.copy(SX + '/box/words.txt', d + '/words.txt')
    for kind, (nb, extra) in KINDS.items():
        for stage in (0, 1):
            out = binp(BOX, kind, stage)
            cmd = [C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', BOX + '/setup3', '--slim', '--remap', '--compact-out', '--regs', '96', '--max-out', '61',
                   '--loop', str(K), '--outer', str(R), '--stride', str(nb * LN * 96), '--coal', '--hoist', '--lean-ld', '--out', out] + extra
            p = subprocess.run(cmd, capture_output=True, text=True, env=C.ENV)
            if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
            c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
            for suf in ('', '.checked', '.layout.json'): shutil.copy(out + suf, binp(TRI, kind, stage) + suf)
            print(kind, 'stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def morton(q):
    v = np.clip((q * 1024).astype(np.uint64), 0, 1023); m = np.zeros(len(q), np.uint64)
    for b in range(10):
        for a in range(3): m |= ((v[:, a] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + a)
    return m


def data():
    """one master list of 128 x 640 x 64 queries drawn from the 1M points (with replacement); per NB the first NB x 640 x 64; Morton order = the same queries sorted by Morton code. CPU counts per fraction."""
    P = np.fromfile(TOP + '/uni1m.f32', '<f4').reshape(-1, 3)
    n = max(NBS) * LN * R; q = P[np.random.default_rng(21).integers(0, len(P), n)]
    for nb in NBS:
        m = nb * LN * R; sub = q[:m]
        for o in ORDERS:
            qq = sub if o == 'random' else sub[np.argsort(morton(sub), kind='stable')]
            a = np.zeros((m, 8), '<f4'); a[:, :3] = qq; a[:, 6] = 1.0; a[:, 7] = 1e-16; a.tofile('%s/rays_%s_%d.rays' % (TOP, o, nb))
            np.save('%s/q_%s_%d.npy' % (TOP, o, nb), qq)
    for nb in NBS:     # counts per block count and order: the Morton order of the first NB x 640 x 64 queries is not a prefix of the sort of all of them (first version sliced it: wrong per ray check, stopped before any result was used)
        for f in FRACS:
            for o in ORDERS:
                qq = np.load('%s/q_%s_%d.npy' % (TOP, o, nb))
                fq = TOP + '/walkq.f32'; qq.astype('<f4').tofile(fq)
                out = subprocess.run([TOP + '/walk', '%s/gas_%g.bin' % (SX, f), fq], capture_output=True, text=True, check=True).stdout.split('\n')
                c = np.array([l.split() for l in out[1:] if l], np.int64); np.save('%s/cnt_%s_%d_%g.npy' % (TOP, o, nb, f), c)
                print('counts NB', nb, o, f, 'nodes %.3f slots %.3f prims %.3f' % tuple(c.mean(0)), flush=True)
    os.remove(TOP + '/walkq.f32')


def hargs(nb, extra, repeat):
    return ['--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(nb), '--coal', '--outer', str(R), '--repeat', str(repeat), '--quick'] + extra


def boxargs(nb, f, repeat): return hargs(nb, ['--scene', SCENE, '--aabb'] + ([] if f == 1.0 else ['--leaf-far']), repeat)


def env(f):
    e = dict(C.ENV, TTU_GPU='1'); e.pop('LEAF_KEEP', None)
    if f not in (0.0, 1.0): e['LEAF_KEEP'] = repr(f)
    return e


def varfile(case, nb):
    f = '%s/var_%s_%d.rays' % (TOP, case, nb)
    if not os.path.exists(f): np.tile(np.array(L.VAR[case][1], '<f4'), (nb * LN * R, 1)).tofile(f)
    return f


def gate():
    for kind, (nb, _) in KINDS.items():
        cases = [(binp(TRI, kind, 0), ['file:' + varfile(c, nb), 'zero', '%s/s0_%s_%s_%s.json' % (RAW, kind, c, C.stamp())] + hargs(nb, ['--scene', L.VAR[c][0], '--gopaque'], 2)) for c in L.VAR]
        if kind.startswith('nc'):
            cases += [(binp(BOX, kind, 0), ['file:%s/rays_random_%d.rays' % (TOP, nb), 'zero', '%s/s0_%s_f%g_%s.json' % (RAW, kind, f, C.stamp())] + boxargs(nb, f, 2)) for f in (0.0, 1.0)]
        n = stagegate.suite(binp(BOX, kind, 1), cases, WRAP, env=env(1.0))
        print('stage 0 passed', kind, n, 'cases', flush=True)


def launch(d, kind, nb, rays, hostargs, label, f=1.0):
    C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); fin = '%s/fin_%s.bin' % (TOP, C.stamp())
    p = subprocess.run([C.VENV, WRAP, binp(d, kind, 1), 'file:' + rays, 'zero', out] + hostargs + ['--dump-final', fin], capture_output=True, text=True, env=env(f), timeout=120)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout:
        if os.path.exists(fin): os.remove(fin)
        sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out)); x = np.fromfile(fin, np.uint32).reshape(-1, 14); os.remove(fin)
    assert len(x) == nb * LN * R, len(x)
    if (x[:, 13] == 0x77777777).any(): sys.exit('STOP unstored rays ' + out)
    ms = [l['ms'] for l in j['launches']]
    return x, st.median(ms[1:] or ms), ms, out


def variants():
    for nb in NBS:
        for case in L.VAR:
            got = {}
            for k in ('b%d' % nb, 'nc%d' % nb):
                x, ms, _, _ = launch(TRI, k, nb, varfile(case, nb), hargs(nb, ['--scene', L.VAR[case][0], '--gopaque'], 4), 'var_%s_%s' % (k, case))
                got[k] = (x[:, [0, 3, 4, 13]], ms)
            a, b = got['b%d' % nb], got['nc%d' % nb]
            same = bool(np.array_equal(a[0], b[0]))
            print('NB %3d variant %-4s hit/prim/t/rounds equal %s | hit words %s | ms base %.4f nocommit %.4f (%.3f)' % (nb, case, same, np.unique(a[0][:, 0]).tolist(), a[1], b[1], b[1] / a[1]), flush=True)
            if not same: sys.exit('STOP variant differs')


def box_run(nb, o, f, label, repeat):
    x, ms, all_ms, out = launch(BOX, 'nc%d' % nb, nb, '%s/rays_%s_%d.rays' % (TOP, o, nb), boxargs(nb, f, repeat), label, f)
    ses = K - x[:, 13].astype(np.int64); m = nb * LN * R
    c = np.load('%s/cnt_%s_%d_%g.npy' % (TOP, o, nb, f)); l = c[:, 1]; d = ses - l
    # the check of F649 (after its first run) and SessExtra_1: sessions = leaf slots + 1 + extra, extra 0 to 5 (the unit enters slots slightly outside the decoded box); one session when nothing is in reach
    if (x[:, 13] <= 0).any() or (d < 0).any() or (d > 6).any() or (f == 0.0 and (ses != 1).any()):
        sys.exit('STOP NB %d %s f %g: out of rounds %d, diff %s %s' % (nb, o, f, int((x[:, 13] <= 0).sum()), np.unique(d, return_counts=True), out))
    ref = '%s/ses_%s_%d_%g.npy' % (TOP, o, nb, f)
    if os.path.exists(ref):
        if not np.array_equal(np.load(ref), ses): sys.exit('STOP sessions per ray differ from the first run ' + out)
    else: np.save(ref, ses)
    return dict(nb=nb, order=o, f=f, ms=ms, launch_ms=all_ms, rays=m, sessions=float(ses.mean()), slots=float(l.mean()), nodes=float(c[:, 0].mean()), file=out)


def go():
    for nb in NBS:     # smallest first, one launch each
        for o in ORDERS:
            for f in FRACS:
                x = box_run(nb, o, f, 'first_nb%d_%s_f%g' % (nb, o, f), 1)
                print('first NB %d %s f %g ok: sessions %.2f slots %.2f, %.3f ms' % (nb, o, f, x['sessions'], x['slots'], x['ms']), flush=True)
    res, sf = [], '%s/summary_%s.json' % (RAW, C.stamp()); nb = max(NBS)
    for rep in range(3):
        for o in ORDERS:
            for f in FRACS:
                clk = subprocess.Popen(['nvidia-smi', '-i', '1', '--query-gpu=clocks.sm,utilization.gpu', '--format=csv,noheader,nounits', '-lms', '20'], stdout=subprocess.PIPE, text=True)
                try: x = box_run(nb, o, f, 'go_%s_f%g_r%d' % (o, f, rep), 40)
                finally:
                    clk.terminate(); out = clk.communicate(timeout=10)[0]
                busy = [int(s.split(',')[0]) for s in out.split('\n') if s.strip() and int(s.split(',')[1]) > 0]
                res.append(dict(x, rep=rep, clocks=busy)); print(o, 'f', f, 'rep', rep, '%.4f ms' % x['ms'], flush=True)
    json.dump(res, open(sf, 'x')); report(sf)


def report(sf):
    res = json.load(open(sf)); allc = [c for x in res for c in x['clocks']]; ck = st.median(allc)
    print('SM clock while busy: median %d MHz, range %d to %d (nvidia-smi sampled)' % (ck, min(allc), max(allc)))
    for o in ORDERS:
        X, Y = [], []
        for f in FRACS:
            rr = [x for x in res if x['f'] == f and x['order'] == o]; ms = [x['ms'] for x in rr]
            cyc = ck * 1e6 * st.median(ms) * 1e-3 * rr[0]['nb'] / rr[0]['rays']; X.append((f, rr[0]['slots'], rr[0]['nodes'], rr[0]['sessions'], st.median(ms), min(ms), max(ms), cyc)); Y.append(cyc)
            print('%-6s f %-3g nodes %.2f slots %.2f sessions %.2f | %.4f ms (%.4f to %.4f) | %.1f rays/us | %.1f cycles per ray per SM' % (o, f, rr[0]['nodes'], rr[0]['slots'], rr[0]['sessions'], st.median(ms), min(ms), max(ms), rr[0]['rays'] / st.median(ms) / 1000, cyc))
        d = {x[0]: x for x in X}
        s = (d[1.0][7] - d[0.0][7]) / (d[1.0][1] - d[0.0][1]); s_ses = (d[1.0][7] - d[0.0][7]) / (d[1.0][3] - d[0.0][3]); line = d[0.0][7] + s * (d[0.5][1] - d[0.0][1])
        print('%s: slope %.2f cycles per CPU leaf slot (%.2f per session) per SM; f 0.5 off the line by %.1f %%' % (o, s, s_ses, 100 * (d[0.5][7] / line - 1)))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    if sys.argv[1] == 'report': report(sys.argv[2])
    else: dict(build=build, data=data, gate=gate, variants=variants, go=go)[sys.argv[1]]()

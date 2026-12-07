"""Leaf slot cost against the number of active SMs (F676; predictions: model/predictions_interf_leaf.md, Task 2). RTX 4090, GPU 1.
The light loop kernel of F649/F653 (--nocommit, one 16 byte record per ray, 20 warps, 64 rounds, uniform 1M points, K 5 boxes, +z point queries) built once for 128 blocks with the SM filter:
blocks whose SM is outside --sm-set exit before any TTU instruction. Sets: 1 SM, 2 siblings, 2 other TPCs, 8, 32 (one SM per TPC), 128 (both SMs of all 64 TPCs). Leaf slot fraction 0, 0.5, 1; random and Morton order.
Reuses LeafSlot_2 (data, builds, per ray checks) with its module globals pointed at /dev/shm/leafslot4.

    run.py build | data | gate | variants | go | report FILE      (stop at the first fault, hang or wrong result)"""
import csv, importlib.util, json, os, shutil, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('ls2', os.path.join(HERE, '..', 'LeafSlot_2', 'run.py')); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
L, C, stagegate = M.L, M.C, M.stagegate
TOP = '/dev/shm/leafslot4'; M.TOP = TOP; M.BOX = TOP + '/box'; M.TRI = TOP + '/tri'
RAW = os.environ.get('LEAFSLOT4_RAW') or os.path.expanduser('~/eoss/notes/tethys/leafslot4'); M.RAW = RAW
NB = 128; M.NBS = (NB,)
M.KINDS.clear(); M.KINDS.update({'b128': (NB, []), 'nc128': (NB, ['--nocommit']), 'sf128': (NB, ['--nocommit', '--smfilter'])})
HALF = 64
SETS = {'sm1': [0], 'sm1b': [70], 'sib2': [0, 1], 'oth2': [0, 2], 'oth8': list(range(0, 16, 2)), 'oth32': list(range(0, 64, 2)), 'all128': list(range(128))}
ORDERS, FRACS = M.ORDERS, (0.0, 0.5, 1.0)
CLKSAMP = '/dev/shm/conc6/clksamp'   # built by Conc_6 prep (Conc_2/clksamp.c)
FILL = 0x77777777


def smof(b): return 2 * b if b < HALF else 2 * (b - HALF) + 1
def active_blocks(s): return [b for b in range(NB) if smof(b) in set(s)]
def smarg(s): return ['--sm-set', ','.join(map(str, s))]


def gate():
    kind = 'sf128'; cases = []
    for name, s in SETS.items():
        for c in L.VAR: cases.append((M.binp(M.TRI, kind, 0), ['file:' + M.varfile(c, NB), 'zero', '%s/s0_%s_%s_%s.json' % (RAW, name, c, C.stamp())] + M.hargs(NB, ['--scene', L.VAR[c][0], '--gopaque'] + smarg(s), 2)))
        for f in (0.0, 1.0): cases.append((M.binp(M.BOX, kind, 0), ['file:%s/rays_random_%d.rays' % (TOP, NB), 'zero', '%s/s0_%s_f%g_%s.json' % (RAW, name, f, C.stamp())] + M.boxargs(NB, f, 2) + smarg(s)))
    n = stagegate.suite(M.binp(M.BOX, kind, 1), cases, M.WRAP, env=M.env(1.0)); print('stage 0 passed', kind, n, 'cases', flush=True)
    # the plain 128 block builds (variants' bases): their own stage 0 cases
    for kind in ('b128', 'nc128'):
        cases = [(M.binp(M.TRI, kind, 0), ['file:' + M.varfile(c, NB), 'zero', '%s/s0_%s_%s_%s.json' % (RAW, kind, c, C.stamp())] + M.hargs(NB, ['--scene', L.VAR[c][0], '--gopaque'], 2)) for c in L.VAR]
        cases += [(M.binp(M.BOX, kind, 0), ['file:%s/rays_random_%d.rays' % (TOP, NB), 'zero', '%s/s0_%s_f%g_%s.json' % (RAW, kind, f, C.stamp())] + M.boxargs(NB, f, 2)) for f in (0.0, 1.0)]
        n = stagegate.suite(M.binp(M.BOX, kind, 1), cases, M.WRAP, env=M.env(1.0)); print('stage 0 passed', kind, n, 'cases', flush=True)


def launch(d, kind, rays, hostargs, label, f=1.0, blocks=None):
    C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); fin = '%s/fin_%s.bin' % (TOP, C.stamp())
    p = subprocess.run([C.VENV, M.WRAP, M.binp(d, kind, 1), 'file:' + rays, 'zero', out] + hostargs + ['--dump-final', fin], capture_output=True, text=True, env=M.env(f), timeout=120)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout:
        if os.path.exists(fin): os.remove(fin)
        sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out)); x = np.fromfile(fin, np.uint32).reshape(M.R, NB, M.LN, 14); os.remove(fin)    # dump order: round, block, lane
    ran = [b for b in range(NB) if (x[:, b, :, 13] != FILL).any()]
    if blocks is not None and ran != blocks: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (ran, blocks, out))
    if any((x[:, b, :, 13] == FILL).any() for b in ran): sys.exit('STOP unstored rays ' + out)
    ms = [l['ms'] for l in j['launches']]
    return x, ran, st.median(ms[1:] or ms), ms, out, j


def variants():
    allb = list(range(NB))
    for case in L.VAR:
        got = {}
        for k, sm in (('b128', None), ('nc128', None), ('sf128', 'all128'), ('sf128', 'sib2'), ('sf128', 'sm1')):
            s = SETS[sm] if sm else None
            bl = active_blocks(s) if s else allb
            x, ran, ms, _, _, _ = launch(M.TRI, k, M.varfile(case, NB), M.hargs(NB, ['--scene', L.VAR[case][0], '--gopaque'] + (smarg(s) if s else []), 4), 'var_%s_%s_%s' % (k, sm or 'plain', case), blocks=bl)
            got[(k, sm)] = (x[:, ran][..., [0, 3, 4, 13]], ms, ran)
        a, b = got[('b128', None)], got[('nc128', None)]
        print('variant %-4s b128 vs nc128: hit/prim/t/rounds equal %s | ms %.4f %.4f (%.3f)' % (case, bool(np.array_equal(a[0], b[0])), a[1], b[1], b[1] / a[1]), flush=True)
        if not np.array_equal(a[0], b[0]): sys.exit('STOP variant nc128 differs from b128')
        for sm in ('all128', 'sib2', 'sm1'):
            c = got[('sf128', sm)]; ref = b[0][:, c[2]]; same = bool(np.array_equal(c[0], ref))
            print('variant %-4s sf128 (%s, %d blocks) vs nc128 on the same blocks: equal %s | hit words %s | ms %.4f vs %.4f' % (case, sm, len(c[2]), same, np.unique(c[0][..., 0]).tolist(), c[1], b[1]), flush=True)
            if not same: sys.exit('STOP variant sf128 differs')


def box_run(name, o, f, label, repeat):
    s = SETS[name]; bl = active_blocks(s)
    x, ran, ms, all_ms, out, j = launch(M.BOX, 'sf128', '%s/rays_%s_%d.rays' % (TOP, o, NB), M.boxargs(NB, f, repeat) + smarg(s), label, f, bl)
    c = np.load('%s/cnt_%s_%d_%g.npy' % (TOP, o, NB, f)).reshape(M.R, NB, M.LN, 3)[:, bl].reshape(-1, 3)
    ses = (M.K - x[..., 13][:, bl].astype(np.int64)).reshape(-1); l = c[:, 1]; d = ses - l
    if (x[..., 13][:, bl] <= 0).any() or (d < 0).any() or (d > 6).any() or (f == 0.0 and (ses != 1).any()):
        sys.exit('STOP %s %s f %g: out of rounds %d, diff %s %s' % (name, o, f, int((x[..., 13][:, bl] <= 0).sum()), np.unique(d, return_counts=True), out))
    ref = '%s/ses_%s_%s_%g.npy' % (TOP, o, name, f)
    if os.path.exists(ref):
        if not np.array_equal(np.load(ref), ses): sys.exit('STOP sessions per ray differ from the first run ' + out)
    else: np.save(ref, ses)
    return dict(set=name, nsm=len(s), order=o, f=f, ms=ms, launch_ms=all_ms, rays=len(ses), sessions=float(ses.mean()), slots=float(l.mean()), nodes=float(c[:, 0].mean()), file=out, t0=[q['t0'] for q in j['launches'] if 't0' in q], t1=[q['t1'] for q in j['launches'] if 't1' in q])


def go():
    os.makedirs(RAW, exist_ok=True)
    for name in SETS:   # smallest first, one launch each
        for o in ORDERS:
            for f in FRACS:
                x = box_run(name, o, f, 'first_%s_%s_f%g' % (name, o, f), 1)
                print('first %s %s f %g ok: sessions %.2f slots %.2f, %.3f ms' % (name, o, f, x['sessions'], x['slots'], x['ms']), flush=True)
    ts = time.strftime('%Y%m%dT%H%M%S'); sf = '%s/summary_%s.json' % (RAW, ts); csvf = '%s/clk_%s.csv' % (RAW, ts)
    gi = int(C.ENV['TTU_GPU']); smp = subprocess.Popen([CLKSAMP, str(gi), csvf], stdin=subprocess.PIPE, text=True); time.sleep(1)
    if smp.poll() is not None: sys.exit('sampler failed')
    res = []; seq = 0
    try:
        for rep in range(3):
            for name in SETS:
                for o in ORDERS:
                    for f in FRACS:
                        x = box_run(name, o, f, 'go_%s_%s_f%g_r%d' % (name, o, f, rep), 40)
                        key = '%s_%s_f%g_r%d_s%d' % (name, o, f, rep, seq); seq += 1
                        for i, (a, b) in enumerate(zip(x['t0'], x['t1'])): smp.stdin.write('%.6f %.6f %s %d\n' % (a, b, key, i))
                        smp.stdin.flush(); res.append(dict(x, rep=rep, key=key)); print(name, o, 'f', f, 'rep', rep, '%.4f ms' % x['ms'], flush=True)
    finally:
        try: smp.stdin.close()
        except Exception: pass
        smp.wait()
    json.dump(res, open(sf, 'x')); print('summary', sf); report(sf)


def report(sf):
    res = json.load(open(sf)); clkf = sf.replace('summary_', 'clk_').replace('.json', '.csv'); clk = {}
    for r in csv.DictReader(open(clkf)): clk.setdefault(r['key'], []).append(float(r['sm']))
    out = {}
    for x in res:
        k = (x['set'], x['order'], x['f']); mhz = st.median(clk[x['key']]) if x['key'] in clk else float('nan')
        out.setdefault(k, []).append(dict(ms=x['ms'], mhz=mhz, cyc=x['ms'] * 1e-3 * mhz * 1e6 * x['nsm'] / x['rays'], slots=x['slots'], nodes=x['nodes'], sessions=x['sessions'], rays=x['rays'], nsm=x['nsm']))
    print('cycles per ray per SM (SM clock of each run from the sampler; median of 3 runs of 40 launches); [clock MHz]')
    tab = {}
    for (name, o, f), v in sorted(out.items(), key=lambda kv: (list(SETS).index(kv[0][0]), kv[0][1], kv[0][2])):
        cyc = st.median(a['cyc'] for a in v); tab[(name, o, f)] = (cyc, v[0]['slots'], v[0]['sessions'], st.median(a['mhz'] for a in v), st.median(a['ms'] for a in v), v[0]['nsm'], v[0]['rays'])
    for name in SETS:
        for o in ORDERS:
            t = {f: tab[(name, o, f)] for f in FRACS}
            s_all = (t[1.0][0] - t[0.0][0]) / (t[1.0][1] - t[0.0][1]); s_up = (t[1.0][0] - t[0.5][0]) / (t[1.0][1] - t[0.5][1]); s_lo = (t[0.5][0] - t[0.0][0]) / (t[0.5][1] - t[0.0][1])
            print('%-6s %-6s nsm %3d | f0 %6.1f f0.5 %6.1f f1 %6.1f cycles | slope 0 to 1 %5.2f, 0 to 0.5 %5.2f, 0.5 to 1 %5.2f | clock %4.0f MHz | rays/us total f1 %.1f' % (name, o, t[1.0][5], t[0.0][0], t[0.5][0], t[1.0][0], s_all, s_lo, s_up, t[1.0][3], t[1.0][6] / t[1.0][4] / 1000))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    if sys.argv[1] == 'report': report(sys.argv[2])
    elif sys.argv[1] == 'build':
        os.makedirs(TOP, exist_ok=True); M.build()
    else: dict(data=M.data, gate=gate, variants=variants, go=go)[sys.argv[1]]()

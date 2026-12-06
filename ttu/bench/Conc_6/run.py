"""Conc_6: F229 and F243 on RTX 6000 Ada (triton, GPU 1) with the LIGHT loop kernel beside setup3's own plain compute stream (predictions: model/predictions_conc_triton.md).
RT: TPCFast_1's `new` build (OptiX group copy, check_seq, --coal --hoist --lean-ld, one 16 B record per ray), 20 warps, R rounds of 640 rays per block, G = 35 blocks on SMs 0, 2, ..., 68 (--smfilter build, --sm-set).
Compute: setup3 --compute TYPE:PLACE[:LIM[:NS]] unchanged (sib = odd SMs below 71, hi = SMs from 71). Rows and clock windows have the Conc_3 format (model/conc3_analyze.py reads them).
Stage gate: stage 1 only after stagegate.suite has run every stage 0 case of this build. Every ray of the last launch of every run is compared with OptiX. Stop at the first fault, hang or wrong result.

    run.py build | gate | smoke | go GROUP REPS      GROUP: f229 | pg | tiny (one arm, both scenes)
"""
import gzip, importlib.util, json, os, shutil, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('tf1', os.path.join(HERE, '..', 'TPCFast_1', 'run.py')); M = importlib.util.module_from_spec(sp); sys.modules['tf1'] = M; sp.loader.exec_module(M)
C = M.C
sys.path.insert(0, os.path.join(HERE, '..', 'Memory_4'))
from prep import make_rays  # noqa: E402
R = int(os.environ.get('CONC6_R', 256)); NB = 35; W = 20; L = 32 * W
TOP = '/dev/shm/conc6'; RAW = os.path.join(C.ROOT, 'notes', 'conc6')
M.TOP = TOP; M.G = NB; M.RAW = RAW
M.KIND = {'new': (R,) + M.KIND['new'][1:]}
FILL = 0x77777777
SMS = ','.join(str(2 * b) for b in range(NB))
SCENES = {'rnd': ('soup:100000', None), 'coh': ('tri1', 1.0), 'miss': ('par:1024:s', 0.0)}
CLKSAMP = os.path.join(HERE, '..', 'Conc_3', 'clksamp')


def rayfile(tag):
    f = '%s/rays_%s_R%d.bin' % (TOP, tag, R)
    if os.path.exists(f): return f
    if tag == 'rnd': a = make_rays(R * NB * L)
    else: a = np.tile(np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4'), (R * NB * L, 1))
    with open(f, 'xb') as o: o.write(a.astype('<f4').tobytes())
    return f


def args(tag, comp, nblocks, repeat):
    sc = SCENES[tag][0]; sms = ','.join(str(2 * b) for b in range(nblocks))
    a = ['--scene', sc, '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(NB), '--repeat', str(repeat), '--quick', '--sms', '0,0', '--sm-set', sms, '--coal', '--outer', str(R), '--gopaque']
    return a + (['--compute', comp] if comp else [])


def arms(group):
    a = []
    def add(t, pl, lim, d=0):
        nm = '%s_%s%d' % ('hi' if pl == 'high' else pl, t, lim) + ('_d%d' % (d // 1000) if d else '')
        a.append((nm, '%s:%s:%d:%d' % (t, pl, lim, d) if d else '%s:%s:%d' % (t, pl, lim)))
    if group in ('f229', 'tiny'):
        for t in ('mem', 'alu', 'l1'):
            for pl in ('sib', 'high'): add(t, pl, 4)
        if group == 'tiny': return [a[0]]
    elif group == 'pg':
        for pl, lim in (('sib', 4), ('high', 2)):
            for t in ('memcg', 'pgfew', 'pgmany', 'pgfar', 'dramfew', 'seqpg'): add(t, pl, lim)
            for t in ('pgfew', 'pgmany', 'memcg'): add(t, pl, lim, 150000)
    else: sys.exit('group')
    return a


def build():
    os.makedirs(RAW, exist_ok=True)
    M.build()
    for t in ('rnd', 'coh', 'miss'): rayfile(t)


def gate():
    s0, s1 = M.binp('new', 0), M.binp('new', 1)
    cases = []
    def add(tag, comp, nb, name):
        cases.append((s0, ['file:' + rayfile(tag), 'zero', '%s/s0_%s_%s.json' % (RAW, name, C.stamp())] + args(tag, comp, nb, 2)))
    for t in SCENES: add(t, None, 1, 'one_' + t)
    for t in SCENES: add(t, None, NB, 'alone_' + t)
    for t in ('rnd', 'coh'):
        for g in ('f229', 'pg'):
            for nm, comp in arms(g): add(t, comp, NB, '%s_%s' % (nm, t))
    add('miss', 'mem:sib:4', 1, 'one_miss_mem'); add('coh', 'mem:sib:4', 1, 'one_coh_mem')
    t = time.time(); n = M.stagegate.suite(s1, cases, M.WRAP, env=C.ENV)
    print('stage 0 passed, %d cases, %.0f s' % (n, time.time() - t), flush=True)


def one(label, tag, comp, nb, repeat, sp=None, key=None):
    """One stage 1 run, every ray of the last launch against OptiX. Returns the row."""
    C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); fin, ref = '%s/fin_%s.bin' % (TOP, C.stamp()), '%s/ref_%s.bin' % (TOP, C.stamp())
    p = subprocess.run([C.VENV, M.WRAP, M.binp('new', 1), 'file:' + rayfile(tag), 'zero', out] + args(tag, comp, nb, repeat) + ['--dump-final', fin, '--dump-ref', ref], capture_output=True, text=True, env=C.ENV, timeout=90)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out))
    a = np.fromfile(fin, np.uint32).reshape(R, NB, L, 14); r = np.fromfile(ref, np.uint32).reshape(R, NB, L, 8); os.remove(fin); os.remove(ref)
    ran = list(range(nb)); done = [b for b in range(NB) if (a[0, b, :, 13] != FILL).any()]
    if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done, ran, out))
    x, y = a[:, ran].reshape(-1, 14), r[:, ran].reshape(-1, 8); h = y[:, 0] == 1
    bad = int((x[:, 13] == FILL).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad: sys.exit('STOP: %d wrong or unstored rays (%s)' % (bad, out))
    want = SCENES[tag][1]
    if want is not None and float(h.mean()) != want: sys.exit('STOP: hit fraction %f (%s)' % (h.mean(), out))
    ms = [l['ms'] for l in j['launches']]; n = len(ran) * L * R
    row = dict(scene={'rnd': 'soup100000', 'coh': 'tri1', 'miss': 'par1024s'}[tag], tag=tag, rays=n, ms=ms, rays_per_us=n / st.median(ms[1:] or ms) / 1000, hit=float(h.mean()), wrong=bad, unstored=0, compute=comp, raw=os.path.basename(out), G=nb)
    if comp:
        rr = [l['citers'] / l['cwin_s'] for l in j['launches'][1:] if l.get('cwin_s')]; row['compute_with_rt'] = st.median(rr); row['compute_alone'] = j['compute_alone_iters'] / j['compute_alone_s']
    if sp is not None and key:
        for i, l in enumerate(j['launches']):
            if 't0' in l: sp.stdin.write('%.6f %.6f %s %d\n' % (l['t0'], l['t1'], key, i))
        sp.stdin.flush()
    return row


def smoke():
    """Smallest launches first: one block, hit ray, miss ray, then with a stream beside it, then 35 blocks alone."""
    for tag, comp, nb in (('coh', None, 1), ('miss', None, 1), ('coh', 'mem:sib:4', 1), ('miss', 'mem:sib:4', 1), ('rnd', None, 1), ('coh', None, NB), ('rnd', None, NB), ('rnd', 'mem:sib:4', NB)):
        x = one('smoke', tag, comp, nb, 4)
        print('smoke %-5s %-12s blocks %2d: %d rays equal OptiX, hit %.3f, %.1f rays/us%s' % (tag, comp, nb, x['rays'], x['hit'], x['rays_per_us'], '' if not comp else ', compute %.3fx alone' % (x['compute_with_rt'] / x['compute_alone'])), flush=True)


def go(group, reps):
    reps = int(reps); ts = time.strftime('%Y%m%dT%H%M%S'); out_json = os.path.join(RAW, 'conc_%s_%s.json' % (group, ts)); csvf = os.path.join(RAW, 'clk_%s_%s.csv' % (group, ts))
    if os.path.exists(out_json) or os.path.exists(csvf): sys.exit('exists')
    gi = int(C.ENV['TTU_GPU'])
    sp = subprocess.Popen([CLKSAMP, str(gi), csvf], stdin=subprocess.PIPE, text=True); time.sleep(1)
    if sp.poll() is not None: sys.exit('sampler failed %s' % sp.returncode)
    rows, seq = [], 0
    try:
        for tag in ('rnd', 'coh'):
            for rep in range(reps):
                for name, comp in [x for arm in arms(group) for x in (('alone%d' % NB, None), arm)]:
                    key = '%s_%s_r%d_s%d' % (name, tag, rep, seq)
                    row = one('%s_%s_r%d' % (name, tag, rep), tag, comp, NB, 9, sp, key)
                    row.update(config=name, rep=rep, seq=seq, key=key); seq += 1; rows.append(row)
                    print('  r%d %-4s %-18s RT %7.1f rays/us wrong %d %s' % (rep, tag, name, row['rays_per_us'], row['wrong'], '' if not comp else '| compute %.3fx alone' % (row['compute_with_rt'] / row['compute_alone'])), flush=True)
                    with open(out_json + '.tmp', 'w') as f: json.dump(rows, f, indent=1)
    finally:
        try: sp.stdin.close()
        except Exception: pass
        sp.wait()
        if os.path.exists(csvf) and os.path.getsize(csvf) > 100e6:
            with open(csvf, 'rb') as fi, gzip.open(csvf + '.gz', 'xb') as fo: shutil.copyfileobj(fi, fo)
            if subprocess.run('zcat %s.gz | cmp - %s' % (csvf, csvf), shell=True).returncode == 0: os.remove(csvf)
    os.rename(out_json + '.tmp', out_json)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    cmd = sys.argv[1]
    go(*sys.argv[2:4]) if cmd == 'go' else {'build': build, 'gate': gate, 'smoke': smoke}[cmd]()

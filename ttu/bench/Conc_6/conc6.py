"""Conc_6: F229 and F243 rerun with the light kernel (predictions: model/predictions_conc_light.md). RTX 4090, GPU 1 (TTU_GPU=1).
Same experiment as Conc_1 / Conc_3 (our checked TTU kernel on G blocks beside a plain compute kernel; arms and placements imported from those runners), but:
  - RT kernel KERNEL = old (Conc_1's lean build: regs 72, --lean) or light (F643/F644 "new": regs 96, --coal --hoist --lean-ld, host --coal);
  - every stage 1 build goes through stagegate.suite first (every stage 0 case of that build: tiny launches and every arm with its compute kernel), as the 2026-12-04 rule requires;
  - an alone run before EVERY arm, the clock sampler on for every group (launch windows), raw files per kernel in RAW/<kernel>/.

    conc6.py prep | run KERNEL GROUP REPS         GROUP: smoke | main | mem | pg | odd     (stops at the first fault, hang, wrong or unstored record)"""
import importlib.util, json, os, shutil, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(HERE, '..', 'Memory_4'))
import common as CM  # noqa: E402
import stagegate  # noqa: E402
from prep import make_rays  # noqa: E402


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


C1 = load('conc1', os.path.join(HERE, '..', 'Conc_1', 'conc_run.py'))
C3 = load('conc3', os.path.join(HERE, '..', 'Conc_3', 'conc3_run.py'))
T = load('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py'))
Q, HALF, LANES, W, K = C1.Q, C1.HALF, C1.LANES, 20, 32
TOP = '/dev/shm/conc6'; D = TOP + '/w'; RAW = os.environ.get('CONC6_RAW') or os.path.expanduser('~/eoss/notes/tethys/conc6'); WRAP = os.path.join(CM.S3, 'run.py')   # CONC6_RAW: raw output elsewhere (home was at its quota on 2026-12-06: /dev/shm, summaries copied after)
KERNEL = {'old': dict(regs='72', bflags=['--lean'], hflags=['--lean']), 'light': dict(regs='96', bflags=['--coal', '--hoist', '--lean-ld'], hflags=['--coal'])}
SCENES = (('soup:100000', 'rnd'), ('tri1', 'coh'))


def prep():
    os.makedirs(TOP); inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', CM.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=CM.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', CM.S3 + '/setup3_dev.cu'], check=True, env=CM.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-o', TOP + '/clksamp', os.path.join(HERE, '..', 'Conc_2', 'clksamp.c'), '-lnvidia-ml'], check=True, env=CM.ENV, capture_output=True)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    print('prep ok')


def arms(group):
    """list of (name, G, compute spec or None)"""
    if group == 'main': return [c for c in C1.configs('main') if c[2]]
    if group == 'smoke': return [('sib_mem1', Q, 'mem:sib:1')]
    if group in ('c4smoke', 'c4sweep', 'c4dram', 'c4thr', 'c4pg', 'c4pg2', 'c4gpc', 'c4str'):    # F675: the Conc_4 footprint sweep (fig09) and F229's throttles with the light kernel; random rays only
        a = []
        def add(t, pl, lim, d=0):
            nm = '%s_%s%d' % ('hi' if pl == 'high' else pl, t, lim) + ('_d%d' % (d // 1000) if d else '')
            a.append((nm, Q, '%s:%s:%d:%d' % (t, pl, lim, d) if d else '%s:%s:%d' % (t, pl, lim)))
        if group == 'c4str':   # F679: pgfew's 32,768 lines at a stride of S lines (S = 1 ... 256), other TPCs; pgstr256 should equal pgmany, pgstr1 pgfew
            for S in (1, 2, 4, 8, 16, 32, 64, 128, 241, 256): add('pgstr%d' % S, 'high', 2)
            add('pgfew', 'high', 2); add('pgmany', 'high', 2)
            return a
        if group == 'c4gpc':   # F678 part 3: fewer RT SMs (blocks on SMs 0, 2, ..., 2G-2), the stream on SMs 64 to 127: does the loss belong to some RT SMs only?
            for G in (8, 16, 24, 32):
                for t in ('pgfew', 'pgmany'): a.append(('G%d_hi_%s2' % (G, t), G, '%s:high:2' % t))
            return a
        if group == 'c4pg2':   # F678 part 2: steady rates without sleep bursts: L2 resident random line streams with 1 to 32 pages per warp load, and small hot sets, on other TPCs
            for t in ('pgfew', 'l2fp4', 'l2fp8', 'l2fp16', 'l2fp32', 'l2fp64p1', 'l2fp64p2', 'l2fp64p4', 'l2fp64p8', 'l2fp64p16', 'l2fp64p32'): add(t, 'high', 2)
            return a
        if group == 'c4pg':    # F678: pgfew on other TPCs against its line rate, and the other page streams unthrottled (hi only; sib pgfew at 0 and 20 us for reference)
            for dn in (0, 5000, 10000, 20000, 40000, 80000, 150000): add('pgfew', 'high', 2, dn)
            add('pgfew', 'high', 1)
            for t in ('pgmany', 'pgodd', 'pgfar', 'memcg'): add(t, 'high', 2)
            add('pgmany', 'high', 2, 20000); add('pgfew', 'sib', 4); add('pgfew', 'sib', 4, 20000)
            return a
        for pl, lim in (('sib', 4), ('high', 2)):
            if group == 'c4thr':
                for d in (0, 150000, 800000): add('mem', pl, lim, d)
            else:
                for t in (('l2fp512', 'l2fp1024') if group == 'c4dram' else ('l2fp40', 'l2fp56', 'l2fp72', 'l2fp96', 'l2fp120', 'dramfew')):
                    add(t, pl, lim); add(t, pl, lim, 150000)
        return a[:1] if group == 'c4smoke' else a
    return C3.arms(group)


def build(kernel, stage, G, R, out):
    k = KERNEL[kernel]
    cmd = [CM.VENV, CM.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--slim', '--remap', '--compact-out', '--regs', k['regs'], '--max-out', '61',
           '--loop', str(K), '--outer', str(R), '--stride', str(G * LANES * 96), '--out', out] + k['bflags']
    p = subprocess.run(cmd, capture_output=True, text=True, env=CM.ENV)
    if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
    c = subprocess.run([CM.VENV, CM.S3 + '/check_seq.py', out], capture_output=True, text=True, env=CM.ENV)
    if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))


def hargs(kernel, scene, G, R, extra, repeat=6):
    return ['--scene', scene, '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(G), '--outer', str(R), '--repeat', str(repeat), '--quick'] + KERNEL[kernel]['hflags'] + extra


def run_wrap(binp, rays, out, args):
    CM.idle()
    p = subprocess.run([CM.VENV, WRAP, binp, 'file:' + rays, 'zero', out] + args, capture_output=True, text=True, env=CM.ENV, timeout=120)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    return p.stdout


def main(kernel, group, reps):
    reps = int(reps); R = int(os.environ.get('CONC_R', 96)); ts = time.strftime('%Y%m%dT%H%M%S')
    raw = '%s/%s' % (RAW, kernel); os.makedirs(raw, exist_ok=True); os.makedirs(D, exist_ok=True)
    out_json = '%s/conc_%s_%s.json' % (raw, group, ts); csvf = '%s/clk_%s_%s.csv' % (raw, group, ts)
    for f in (out_json, csvf):
        if os.path.exists(f): sys.exit('exists ' + f)
    for f in ('words.txt', 'setup3_dev.ptx'): shutil.copy(TOP + '/' + f, D)
    AR = arms(group); SC = SCENES[:1] if group.startswith('c4') else SCENES; Gs = sorted({g for _, g, _ in AR} | {Q})
    b = {}
    for G in Gs:
        for stg in (0, 1): b[(stg, G)] = '%s/%s_s%d_g%d' % (D, kernel, stg, G); build(kernel, stg, G, R, b[(stg, G)]); print(kernel, 'stage', stg, 'G', G, 'check_seq ALL PASS', flush=True)
    for stg in (0, 1): b[(stg, 'tiny')] = '%s/%s_s%d_tiny' % (D, kernel, stg); build(kernel, stg, Q, 2, b[(stg, 'tiny')])
    # rays: one file per scene and G (every G x LANES x R rays), a tiny file per scene
    rays, small = {}, {}
    for scene, kind in SCENES:
        tag = scene.replace(':', ''); n_max = max(Gs) * LANES * R
        allr = make_rays(n_max) if kind == 'rnd' else np.repeat(np.array([[0, 0, -1, 0, 0, 0, 1, 1e16]], np.float32), n_max, axis=0)
        for G in Gs: f = '%s/rays_%s_g%d.bin' % (D, tag, G); allr[:G * LANES * R].astype('<f4').tofile(f); rays[(tag, G)] = f
        small[tag] = '%s/rays_small_%s.bin' % (D, tag); allr[:Q * LANES * 2].astype('<f4').tofile(small[tag])
    # stage gate: every stage 0 case of every stage 1 build (stage 0 = same build with the group as NOPs; compute kernels still run)
    for G in Gs:
        cases = []
        for scene, kind in SCENES:
            tag = scene.replace(':', '')
            cases.append((b[(0, G)], ['file:' + rays[(tag, G)], 'zero', '%s/s0_alone%d_%s_%s.json' % (raw, G, tag, CM.stamp())] + hargs(kernel, scene, G, R, [])))
            for name, g, comp in AR:
                if g == G: cases.append((b[(0, G)], ['file:' + rays[(tag, G)], 'zero', '%s/s0_%s_%s_%s.json' % (raw, name, tag, CM.stamp())] + hargs(kernel, scene, G, R, ['--compute', comp])))
        print('stage 0 passed', kernel, 'G', G, stagegate.suite(b[(1, G)], cases, WRAP, env=CM.ENV), 'cases', flush=True)
    cases = [(b[(0, 'tiny')], ['file:' + small[s.replace(':', '')], 'zero', '%s/s0_tiny_%s_%s.json' % (raw, s.replace(':', ''), CM.stamp())] + hargs(kernel, s, Q, 2, [], 2)) for s, _ in SCENES]
    print('stage 0 passed', kernel, 'tiny', stagegate.suite(b[(1, 'tiny')], cases, WRAP, env=CM.ENV), 'cases', flush=True)
    gc = CM.subprocess  # noqa: F841
    import gpucfg
    gi = gpucfg.load().index
    sp = subprocess.Popen([TOP + '/clksamp', str(gi), csvf], stdin=subprocess.PIPE, text=True); time.sleep(1)
    if sp.poll() is not None: sys.exit('sampler failed %s' % sp.returncode)
    rows = []; seq = [0]

    def window(rj, key):
        j = json.load(open(rj))
        for i, l in enumerate(j['launches']):
            if 't0' in l: sp.stdin.write('%.6f %.6f %s %d\n' % (l['t0'], l['t1'], key, i))
        sp.stdin.flush()

    def one(name, G, comp, tag, scene, rep):
        n = G * LANES * R; cx = ['--compute', comp] if comp else []
        fin, ref = D + '/fin.bin', D + '/ref.bin'; rj = '%s/%s_%s_r%d_%s.json' % (raw, name, tag, rep, CM.stamp())
        run_wrap(b[(1, G)], rays[(tag, G)], rj, hargs(kernel, scene, G, R, cx + ['--optix-repeat', '1', '--dump-final', fin, '--dump-ref', ref]))
        j = json.load(open(rj)); L = j['launches'][1:]; ms = [l['ms'] for l in L]; rate = n / st.median(ms) / 1000
        a = np.fromfile(fin, np.uint32).reshape(-1, 14); r = np.fromfile(ref, np.uint32).reshape(-1, 8)
        hit = (a[:, 0] & 1) != 0; rh = r[:, 0] != 0; both = hit & rh
        bad = int((hit != rh).sum()) + int((both & (np.abs(a[:, 4].view(np.float32)) != r[:, 1].view(np.float32))).sum()) + int((both & ((a[:, 3] & 0x1fffffff).astype(np.int64) != r[:, 2].astype(np.int64))).sum())
        unst = int((a[:, 13] == 0x77777777).sum()); key = '%s_%s_r%d_s%d' % (name, tag, rep, seq[0])
        row = dict(kernel=kernel, scene=tag, config=name, rep=rep, seq=seq[0], key=key, G=G, rays=n, ms=ms, rays_per_us=rate, wrong=bad, unstored=unst, compute=comp, raw=os.path.basename(rj))
        if comp:
            rr = [l['citers'] / l['cwin_s'] for l in L if l.get('cwin_s')]; row['compute_with_rt'] = st.median(rr); row['compute_alone'] = j['compute_alone_iters'] / j['compute_alone_s']
            row['lines_per_s'] = [l['citers'] / l['cwin_s'] * 12288 for l in L if l.get('cwin_s')]; row['lat_cyc'] = [l['clat_cyc'] / l['clat_n'] for l in L if l.get('clat_n')]
        window(rj, key); seq[0] += 1; rows.append(row)
        print('  r%d %-10s %-18s RT %7.1f rays/us wrong %d unstored %d %s' % (rep, tag, name, rate, bad, unst, '' if not comp else '| compute %.3fx alone' % (row['compute_with_rt'] / row['compute_alone'])), flush=True)
        for f in (fin, ref):
            if os.path.exists(f): os.remove(f)
        with open(out_json + '.tmp', 'w') as f: json.dump(rows, f, indent=1)
        if bad or unst: sys.exit('STOP: wrong result or unstored record in %s %s rep %d' % (tag, name, rep))

    try:
        for scene, kind in SCENES:    # smallest first: the tiny launch (no compute)
            tag = scene.replace(':', '')
            run_wrap(b[(1, 'tiny')], small[tag], '%s/s1_tiny_%s_%s.json' % (raw, tag, CM.stamp()), hargs(kernel, scene, Q, 2, [], 2)); print(tag, 'tiny stage 1 ok', flush=True)
        for scene, kind in SC:
            tag = scene.replace(':', '')
            for rep in range(reps):
                for name, G, comp in AR:
                    one('alone%d' % G, G, None, tag, scene, rep); one(name, G, comp, tag, scene, rep)
    finally:
        try: sp.stdin.close()
        except Exception: pass
        sp.wait()
        for f in os.listdir(D):
            if f.startswith('rays_'): os.remove(os.path.join(D, f))
    os.rename(out_json + '.tmp', out_json); shutil.rmtree(D)
    print('done', out_json)


if __name__ == '__main__':
    if sys.argv[1] == 'prep': prep()
    else: main(*sys.argv[2:5])

"""BVH_7 part 2 (predictions: model/predictions_bvh_window_tiling.md, committed first): box rejection edit (scene box, setup3 --poke-leaf) and leaf window edits (scene win, setup3 --poke-window).
ONE warp, GPU 1, stage 0 gate (every case) before stage 1, every launch under ttu/harness/setup3/run.py (timeout -k 2 30), stops at the first fault or hang.
    run2.py build | prep | gate | go LABEL SCENE RAYFILE EDIT|none | analyze        (/usr/bin/python3; raw results notes/bvh7 with timestamped names)"""
import glob, json, os, random, struct, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, HERE)
import common as C  # noqa: E402
import stagegate  # noqa: E402
import blocks2  # noqa: E402
TOP = '/dev/shm/bvh7hw2'; RAW = os.path.join(ROOT, 'notes', 'bvh7'); WRAP = os.path.join(C.S3, 'run.py')
fl = lambda u: struct.unpack('<f', struct.pack('<I', u))[0]
A, B, Cc = (0.25, 0.25, 2.0), (0.75, 0.25, 2.0), (0.25, 0.75, 2.0)
T0 = ((0.2, 0.2, 2.0), (0.4, 0.2, 2.0), (0.2, 0.4, 2.0)); T1 = ((0.24, 0.24, 3.0), (0.44, 0.24, 3.0), (0.24, 0.44, 3.0)); T2 = ((0.6, 0.2, 2.0), (0.8, 0.2, 2.0), (0.6, 0.4, 2.0))
SCENES = {'box': [(A, B, Cc)], 'win': [T0, T1, T2]}
EDITS = {'e4_b_x_out': ('box', '--poke-leaf'), 'w1_firstref': ('win', '--poke-window'), 'w2_slot0_end': ('win', '--poke-window')}
def wbin(stage): return '%s/words_s%d' % (TOP, stage)
def scene_file(s): return '%s/%s.f32' % (TOP, s)


def build():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', C.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', C.S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    import importlib.util
    sp = importlib.util.spec_from_file_location('tsem', os.path.join(ROOT, 'ttu', 'bench', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for stage in (0, 1):
        out = wbin(stage)
        p = subprocess.run([C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--out', out], capture_output=True, text=True, env=C.ENV)
        if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
        c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('words stage', stage, 'check_seq ALL PASS', flush=True)


def emargin(tri, x, y):
    m = 1e9
    for i in range(3):
        (x0, y0, _), (x1, y1, _) = tri[i], tri[(i + 1) % 3]; l = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5; m = min(m, abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / l)
    return m
def inside(tri, x, y):
    (x0, y0, _), (x1, y1, _), (x2, y2, _) = tri; d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2); u = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / d; v = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / d
    return u >= 0 and v >= 0 and u + v <= 1
def bary(tri, x, y):
    (x0, y0, _), (x1, y1, _), (x2, y2, _) = tri; d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / d, ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d


def box_rays():
    """16 rays inside the E4 triangle and the old box (x 0.3 to 0.7), 16 inside it with x 0.85 to 1.4 (outside the box); margin 0.008"""
    E4 = (A, (1.5, 0.25, 2.0), Cc); r = random.Random(3); pin, pout = [], []
    while len(pin) < 16 or len(pout) < 16:
        p = (round(r.uniform(0.3, 0.7), 4), round(r.uniform(0.26, 0.74), 4)); q = (round(r.uniform(0.85, 1.4), 4), round(r.uniform(0.255, 0.45), 4))
        if inside(E4, *p) and emargin(E4, *p) >= 0.008 and len(pin) < 16: pin.append(p)
        if inside(E4, *q) and emargin(E4, *q) >= 0.008 and len(pout) < 16: pout.append(q)
    return pin + pout


def win_rays():
    r = random.Random(4); cat = {'both': [], 't0': [], 't1': [], 't2': [], 'none': []}; want = {'both': 8, 't0': 4, 't1': 4, 't2': 8, 'none': 8}
    while any(len(cat[k]) < want[k] for k in cat):
        p = (round(r.uniform(0.1, 0.9), 4), round(r.uniform(0.1, 0.6), 4))
        if min(emargin(t, *p) if inside(t, *p) else 1 for t in (T0, T1, T2)) < 0.012: continue
        if any(not inside(t, *p) and emargin(t, *p) < 0.012 for t in (T0, T1, T2)) : continue   # also keep clear of the edges from outside
        i0, i1, i2 = (inside(t, *p) for t in (T0, T1, T2))
        k = 'both' if i0 and i1 else 't0' if i0 else 't1' if i1 else 't2' if i2 else 'none'
        if len(cat[k]) < want[k]: cat[k].append(p)
    return cat['both'] + cat['t0'] + cat['t1'] + cat['t2'] + cat['none']


def predict(scene, edit):
    """per ray (hit, t, u, v) from CPU geometry; the edit says which triangles are still visible in their slot"""
    if scene == 'box':
        tris = [(A, (1.5, 0.25, 2.0), Cc)] if edit == 'e4_b_x_out' else [(A, B, Cc)]; pts = box_rays(); vis = [True]; out = []
        for x, y in pts:
            ok = inside(tris[0], x, y) and (edit != 'e4_b_x_out' or x <= 0.75)   # prediction R2: the stored slot box (x up to 0.75) rejects the rest
            out.append(dict(hit=ok, t=2.0 if ok else None, uv=bary(tris[0], x, y) if ok else None))
        return pts, out
    pts = win_rays(); tris = [T0, T1, T2]; vis = [True, True, True]
    if edit == 'w1_firstref': vis[0] = False
    if edit == 'w2_slot0_end': vis[2] = False
    out = []
    for x, y in pts:
        best = None
        for k, t in enumerate(tris):
            if vis[k] and inside(t, x, y):
                tt = t[0][2]
                if best is None or tt < best[0]: best = (tt, k)
        out.append(dict(hit=best is not None, t=best[0] if best else None, uv=bary(tris[best[1]], x, y) if best else None))
    return pts, out


def prep():
    os.makedirs(TOP, exist_ok=True)
    for s, tris in SCENES.items(): open(scene_file(s), 'wb').write(b''.join(struct.pack('<9f', *[c for v in t for c in v]) for t in tris))
    P = {}
    for scene in SCENES:
        pts = box_rays() if scene == 'box' else win_rays()
        with open('%s/rays_%s_set.bin' % (TOP, scene), 'wb') as f:
            for x, y in pts: f.write(struct.pack('<8f', x, y, 0.0, 0.0, 0.0, 0.0, 1.0, 1e16))
        with open('%s/rays_%s_miss.bin' % (TOP, scene), 'wb') as f:
            for i in range(32): f.write(struct.pack('<8f', 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1e16))
        hx = (0.5, 0.3) if scene == 'box' else win_rays()[0]
        with open('%s/rays_%s_hit.bin' % (TOP, scene), 'wb') as f:
            for i in range(32): f.write(struct.pack('<8f', hx[0], hx[1], 0.0, 0.0, 0.0, 0.0, 1.0, 1e16))
        P[scene] = {}
        for edit in ['none'] + [e for e, (s, _) in EDITS.items() if s == scene]:
            pts2, pr = predict(scene, edit); P[scene][edit] = pr
            base = predict(scene, 'none')[1]
            print('%-4s %-14s hits %2d of 32; lanes differing from the unedited prediction: %s' % (scene, edit, sum(p['hit'] for p in pr), [i for i in range(32) if pr[i]['hit'] != base[i]['hit'] or pr[i]['t'] != base[i]['t']]))
    json.dump(P, open(TOP + '/pred.json', 'w'))


def sargs(scene, extra): return ['--scene', 'tris:' + scene_file(scene), '--warps', '1'] + list(extra)


def ensure_gas(scene):
    p = '%s/gas_ref_%s.bin' % (TOP, scene)
    if not os.path.exists(p):
        C.idle(); out = '%s/s0_ref_%s_%s.json' % (RAW, scene, C.stamp())
        r = subprocess.run([C.VENV, WRAP, wbin(0), 'file:%s/rays_%s_miss.bin' % (TOP, scene), 'zero', out] + sargs(scene, ['--dump-gas', p]), capture_output=True, text=True, env=C.ENV, timeout=120)
        if r.returncode: sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
    return open(p, 'rb').read()


def edit_file(name, gas):
    if name == 'none': return None
    leaf = struct.unpack_from('<Q', gas, 0x10)[0]; root = struct.unpack_from('<Q', gas, 0x20)[0]; u = lambda o: struct.unpack_from('<I', gas, o)[0]
    if name == 'e4_b_x_out':
        pk = [(leaf + 12, (u(leaf + 12) & ~7) | 7)]   # x field of vertex 1, 5 -> 7: x 0.75 -> 1.5
        blk0 = bytearray(gas[leaf:leaf + 128])
        for o, v in pk: blk0[o - leaf:o - leaf + 4] = struct.pack('<I', v)
        nt, ids, uq, tris, pos = blocks2.decode_block(bytes(blk0)); got = tuple(tuple(fl(x) for x in v) for v in tris[uq[0]]); assert got == (A, (1.5, 0.25, 2.0), Cc), got
    elif name == 'w1_firstref':
        old = u(root + 0x14); assert (old >> 24) & 15 == 0, hex(old); pk = [(root + 0x14, old | (1 << 24))]
    elif name == 'w2_slot0_end':
        slots = [(s, gas[root + 0x20 + 8 * s: root + 0x28 + 8 * s]) for s in range(12)]; slots = [(s, b) for s, b in slots if not (b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0)]
        (s0, b0), (s1, b1) = slots[0], slots[1]; assert b0[7] & 7 == 0 and b1[7] & 7 == 0 and (b0[7] >> 3) & 15 == 1 and (b1[7] >> 3) & 15 == 2, (list(b0), list(b1))
        pk = [(root + 0x24 + 8 * s0, (u(root + 0x24 + 8 * s0) & 0x00ffffff) | ((b0[7] & 0x87 | (2 << 3)) << 24))]
    path = '%s/pk_%s.txt' % (TOP, name); open(path, 'w').write(''.join('%d %d\n' % (o, v - (1 << 32) if v >= 1 << 31 else v) for o, v in pk)); return path


def gate():
    cases = []
    def case(scene, rays, name, tag):
        pf = edit_file(name, ensure_gas(scene)); out = '%s/s0_%s_%s.json' % (RAW, tag, C.stamp())
        cases.append((wbin(0), ['file:%s/rays_%s_%s.bin' % (TOP, scene, rays), 'zero', out] + sargs(scene, ([ '--poke', pf, EDITS[name][1]] if pf else []))))
    for sc in SCENES: case(sc, 'set', 'none', sc + '_ctl'); case(sc, 'miss', 'none', sc + '_ctlmiss')
    for e, (sc, fl_) in EDITS.items():
        for r in ('set', 'hit', 'miss'): case(sc, r, e, e + '_' + r)
    n = stagegate.suite(wbin(1), cases, WRAP, env=C.ENV); print('stage 0 passed, %d cases' % n, flush=True)


def go(label, scene, rayfile, name, timeout=30):
    pf = edit_file(name, ensure_gas(scene)); C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); assert not os.path.exists(out)
    gasf = '%s/gas_%s_%s.bin' % (TOP, label, C.stamp()); ex = ['--dump-gas', gasf] + (['--poke', pf, EDITS[name][1]] if pf else [])
    t = time.time()
    try: p = subprocess.run([C.VENV, WRAP, wbin(1), 'file:' + rayfile, 'zero', out] + sargs(scene, ex), capture_output=True, text=True, env=dict(C.ENV, TTU_TIMEOUT=str(timeout)), timeout=timeout + 60)
    except subprocess.TimeoutExpired: print('STOP: wrapper itself timed out'); sys.exit(9)
    ok = p.returncode == 0 and 'exit 0' in p.stdout and 'ttu_one: no error' in p.stdout
    print('%-20s %-5s edit %-14s exit %d %.1f s ok %s | %s' % (label, scene, name, p.returncode, time.time() - t, ok, [l for l in p.stdout.splitlines() if l.startswith(('poke',))]))
    if not ok: print(p.stdout[-1500:], p.stderr[-1500:]); sys.exit(1)


def lanes(j):
    r = []
    for o in j['out']:
        r.append(None if (o[45] == 0xffffffff and o[44] == 0xffffffff and o[32] == 0xffffffff and o[33] == 0xffffffff) else dict(t=fl(o[45] & 0x7fffffff), u=fl(o[32] & 0x7fffffff), v=fl(o[33])))
    return r


def analyze():
    P = json.load(open(TOP + '/pred.json'))
    def newest(label): fs = sorted(glob.glob('%s/%s_2*.json' % (RAW, label))); return fs[-1]
    for scene, edit, label in [('box', 'none', 'b_ctl_set'), ('box', 'e4_b_x_out', 'e4_set'), ('win', 'none', 'w_ctl_set'), ('win', 'w1_firstref', 'w1_set'), ('win', 'w2_slot0_end', 'w2_set')]:
        j = json.load(open(newest(label))); L = lanes(j); pr = P[scene][edit]; bad = []
        for i in range(32):
            got = L[i] is not None
            if pr[i]['hit'] != got: bad.append((i, 'hit', pr[i]['hit'], got)); continue
            if got:
                t = pr[i]['t']; u, v = pr[i]['uv']
                if abs(L[i]['t'] - t) / t > 1e-5 or max(abs(L[i]['u'] - u), abs(L[i]['v'] - v)) > 1e-5: bad.append((i, 'tuv', (t, u, v), (L[i]['t'], L[i]['u'], L[i]['v'])))
        print('%-5s %-14s predicted hits %2d got %2d, lanes differing from the prediction: %d %s | OptiX reference hits (unedited) %d' % (scene, edit, sum(p['hit'] for p in pr), sum(x is not None for x in L), len(bad), bad[:8], sum(r['hit'] for r in j['ref'])))
    for label in ('b_ctl_miss', 'e4_miss', 'w_ctl_miss', 'w1_miss', 'w2_miss', 'e4_hit', 'w1_hit', 'w2_hit'):
        L = lanes(json.load(open(newest(label)))); print('%-10s' % label, 'all 32 lanes miss' if all(x is None for x in L) else 'hit t=%s' % sorted({round(x['t'], 4) for x in L if x}), 'lanes hit: %d' % sum(x is not None for x in L))


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'build': build()
    elif a == 'prep': prep()
    elif a == 'gate': gate()
    elif a == 'go': go(*sys.argv[2:6])
    elif a == 'analyze': analyze()

"""BVH_7 hardware test (predictions: model/predictions_bvh_edit.md, committed first): edit stored vertex words of OptiX's one triangle GAS (triangle block section only, setup3 --poke-leaf) and compare the traversal unit's
answers with CPU predictions. ONE warp, GPU 1 (TTU_GPU=1). Stage 0 gate (every case) before stage 1; every launch under ttu/harness/setup3/run.py (timeout -k 2 30); stops at the first fault or hang.

    run.py build | prep | gate | go LABEL RAYFILE EDIT|none      (/usr/bin/python3; raw results to notes/bvh7 with timestamped names)"""
import json, os, struct, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import common as C  # noqa: E402
import stagegate  # noqa: E402
TOP = '/dev/shm/bvh7hw'; RAW = os.path.join(ROOT, 'notes', 'bvh7'); WRAP = os.path.join(C.S3, 'run.py')
A, B, Cc = (0.25, 0.25, 2.0), (0.75, 0.25, 2.0), (0.25, 0.75, 2.0)
f32 = lambda x: struct.unpack('<f', struct.pack('<f', x))[0]
u32 = lambda x: struct.unpack('<I', struct.pack('<f', x))[0]
fl = lambda u: struct.unpack('<f', struct.pack('<I', u))[0]
def wbin(stage): return '%s/words_s%d' % (TOP, stage)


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
        print('words stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def edge_margin(tri, x, y):
    """smallest distance of the 2D point to a triangle edge (xy plane)"""
    m = 1e9
    for i in range(3):
        (x0, y0, _), (x1, y1, _) = tri[i], tri[(i + 1) % 3]
        l = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5; m = min(m, abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / l)
    return m


def inside(tri, x, y):
    (x0, y0, _), (x1, y1, _), (x2, y2, _) = tri
    d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2); u = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / d; v = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / d
    return u >= 0 and v >= 0 and u + v <= 1


def bary(tri, x, y):
    """OptiX u, v = weights of vertices 1 and 2 at the hit point"""
    (x0, y0, _), (x1, y1, _), (x2, y2, _) = tri; d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / d, ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d


# the edits: new vertices (all of them) as the decoder rules (docs: model/results_bvh_spec.md) say they read back
EDITS = {   # name: (description, new triangle, GAS words changed (index in block, new value as function of old words))
    'e1_anchor_x': ('anchor vertex x low bit 22 set: 0.25 -> 0.375, only the anchor moves (its x is not shared)', ((0.375, 0.25, 2.0), B, Cc)),
    'e2_b_x': ('vertex 1 x stored field (3 bits above the shared trailing zeros) changed: 0.75 -> 0.5, only vertex 1 moves', (A, (0.5, 0.25, 2.0), Cc)),
    'e3_anchor_z_prefix': ('anchor z bit 23 set: the shared z prefix changes, so all three z become 4.0 (outside the node box z = 2)', ((0.25, 0.25, 4.0), (0.75, 0.25, 4.0), (0.25, 0.75, 4.0))),
}


def rays_set():
    """32 rays +z from z = 0 at xy points (seed 5) at least 0.012 from every edge of the unedited and the two moved triangles: 8 where only e1 changes the hit, 8 where only e2 does, 8 inside all three, 8 outside all three"""
    import random
    r = random.Random(5); tris = [(A, B, Cc), ((0.375, 0.25, 2.0), B, Cc), (A, (0.5, 0.25, 2.0), Cc)]
    pool = [(round(r.uniform(0.15, 0.85), 4), round(r.uniform(0.15, 0.85), 4)) for _ in range(4000)]
    pool = [p for p in pool if all(edge_margin(t, *p) >= 0.012 for t in tris)]
    h = lambda p: tuple(inside(t, *p) for t in tris)
    sel = []
    for want in ((True, False, True), (True, True, False), (True, True, True), (False, False, False)):
        sel += [p for p in pool if h(p) == want][:8]
    assert len(sel) == 32, len(sel)
    return sel


def prep():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    with open(TOP + '/tri.f32', 'wb') as f: f.write(struct.pack('<9f', *A, *B, *Cc))
    pts = rays_set(); base = (A, B, Cc)
    with open(TOP + '/rays_set.bin', 'wb') as f:
        for x, y in pts: f.write(struct.pack('<8f', x, y, 0.0, 0.0, 0.0, 0.0, 1.0, 1e16))
    with open(TOP + '/rays_miss.bin', 'wb') as f:
        for i in range(32): f.write(struct.pack('<8f', 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1e16))
    with open(TOP + '/rays_hit.bin', 'wb') as f:   # one ray that hits the unedited triangle and every edit's triangle that keeps it: (0.30, 0.30)
        for i in range(32): f.write(struct.pack('<8f', 0.45, 0.30, 0.0, 0.0, 0.0, 0.0, 1.0, 1e16))
    pred = {'rays': pts}
    for name, tri in [('base', base)] + [(k, v[1]) for k, v in EDITS.items()]:
        hit = [inside(tri, x, y) for x, y in pts]; mg = min(edge_margin(tri, x, y) for x, y in pts)
        pred[name] = dict(hit=hit, t=[tri[0][2] if h else None for h in hit], uv=[bary(tri, x, y) if h else None for (x, y), h in zip(pts, hit)], margin=mg)
        print('%-20s hits %2d of 32   smallest edge distance of any ray %.4f' % (name, sum(hit), mg))
    for k in EDITS: print('  %-20s lanes that change hit vs base: %s' % (k, [i for i in range(32) if pred[k]['hit'][i] != pred['base']['hit'][i]]))
    json.dump(pred, open(TOP + '/pred.json', 'w'))


def sargs(extra): return ['--scene', 'tris:' + TOP + '/tri.f32', '--warps', '1'] + list(extra)


def edit_file(name, gas):
    """poke file (byte offset, int32 value) from the GAS image of this scene (a stage 0 dump); returns None for 'none'"""
    if name == 'none': return None
    leaf = struct.unpack_from('<Q', gas, 0x10)[0]; w = lambda i: struct.unpack_from('<I', gas, leaf + 4 * i)[0]
    assert (fl(w(0)), fl(w(1)), fl(w(2))) == A, 'block word 0..2 is not the anchor vertex'
    if name == 'e1_anchor_x': pk = [(leaf + 0, w(0) | (1 << 22))]
    elif name == 'e2_b_x': pk = [(leaf + 12, (w(3) & ~7) | 4)]   # x field of vertex 1 = 3 bits at stream bit 96 (word 3 bits 0..2): 5 -> 4
    elif name == 'e3_anchor_z_prefix': pk = [(leaf + 8, w(2) | (1 << 23))]
    # the decoder (model/results_bvh_spec.md) must read the edited block as the triangle this edit is predicted to give
    sys.path.insert(0, HERE); import blocks2
    blk0 = bytearray(gas[leaf:leaf + 128])
    for o, v in pk: blk0[o - leaf:o - leaf + 4] = struct.pack('<I', v)
    nt, ids, uniq, tris, pos = blocks2.decode_block(bytes(blk0)); got = tuple(tuple(fl(x) for x in v) for v in tris[uniq[0]])
    assert got == tuple(tuple(v) for v in EDITS[name][1]), (name, got, EDITS[name][1])
    path = '%s/pk_%s.txt' % (TOP, name); open(path, 'w').write(''.join('%d %d\n' % (o, v - (1 << 32) if v >= 1 << 31 else v) for o, v in pk)); return path


def ensure_gas():
    p = '%s/gas_ref.bin' % TOP
    if not os.path.exists(p):
        C.idle(); out = '%s/s0_ref_%s.json' % (RAW, C.stamp())
        r = subprocess.run([C.VENV, WRAP, wbin(0), 'file:' + TOP + '/rays_miss.bin', 'zero', out] + sargs(['--dump-gas', p]), capture_output=True, text=True, env=C.ENV, timeout=120)
        if r.returncode: sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
    return open(p, 'rb').read()


def gate():
    gas = ensure_gas(); cases = []
    def case(rf, name, tag):
        pf = edit_file(name, gas); out = '%s/s0_%s_%s.json' % (RAW, tag, C.stamp())
        cases.append((wbin(0), ['file:' + rf, 'zero', out] + sargs((['--poke', pf, '--poke-leaf'] if pf else []))))
    case(TOP + '/rays_set.bin', 'none', 'ctl'); case(TOP + '/rays_miss.bin', 'none', 'ctlmiss')
    for k in EDITS:
        case(TOP + '/rays_set.bin', k, k + '_set'); case(TOP + '/rays_hit.bin', k, k + '_hit'); case(TOP + '/rays_miss.bin', k, k + '_miss')
    n = stagegate.suite(wbin(1), cases, WRAP, env=C.ENV); print('stage 0 passed, %d cases' % n, flush=True)


def go(label, rayfile, name, timeout=30):
    gas = ensure_gas(); pf = edit_file(name, gas); C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); assert not os.path.exists(out)
    gasf = '%s/gas_%s_%s.bin' % (TOP, label, C.stamp())
    ex = ['--dump-gas', gasf] + (['--poke', pf, '--poke-leaf'] if pf else [])
    t = time.time()
    try: p = subprocess.run([C.VENV, WRAP, wbin(1), 'file:' + rayfile, 'zero', out] + sargs(ex), capture_output=True, text=True, env=dict(C.ENV, TTU_TIMEOUT=str(timeout)), timeout=timeout + 60)
    except subprocess.TimeoutExpired: print('STOP: wrapper itself timed out'); sys.exit(9)
    ok = p.returncode == 0 and 'exit 0' in p.stdout and 'ttu_one: no error' in p.stdout
    print('%-24s edit %-20s exit %d %.1f s ok %s | %s' % (label, name, p.returncode, time.time() - t, ok, [l for l in p.stdout.splitlines() if l.startswith(('poke', 'GPU', 'ttu_one:'))]))
    if not ok: print(p.stdout[-1500:], p.stderr[-1500:]); sys.exit(1)
    return out, gasf


def decode(j):
    """per lane: None for a miss (all ones), else (t, u, v, flags word) from R45 (= -t, sign set), R32 (u, sign = back face), R33, R44"""
    res = []
    for l in range(32):
        o = j['out'][l]
        if o[45] == 0xffffffff and o[44] == 0xffffffff and o[32] == 0xffffffff: res.append(None)
        else: res.append((-fl(o[45] ^ 0x80000000) if False else fl(o[45] & 0x7fffffff), fl(o[32] & 0x7fffffff), fl(o[33]), o[44], o[32] >> 31))
    return res


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'build': build()
    elif a == 'prep': prep()
    elif a == 'gate': gate()
    elif a == 'go': go(sys.argv[2], sys.argv[3], sys.argv[4])

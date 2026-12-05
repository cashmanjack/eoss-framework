"""Precision of the unit's box and triangle tests (predictions: model/precision/predictions.md). GPU 1. Raw under /dev/shm/prec.

    run.py box RAW        CPU + OptiX only (--no-ttu): one or two custom primitives per scene, built by OptiX; the tested box is the QUANTIZED box read from the node
    run.py tri RAW        OptiX only: leak test on shared edges and vertices
    run.py ttu RAW        a subset of the box scenes repeated with our own traversal group (stage gate, one session per ray) against OptiX's decisions
Builds are Boxcost_1's (/dev/shm/boxcost/setup3_s0, _s1: build them first)."""
import itertools, json, os, shutil, struct, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Boxcost_1'))
import importlib.util
sp = importlib.util.spec_from_file_location('box', os.path.join(HERE, '..', 'Boxcost_1', 'run.py')); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
import stagegate  # noqa: E402
TOP = '/dev/shm/prec'
S0, S1 = B.TOP + '/setup3_s0', B.TOP + '/setup3_s1'
CONFIGS = list(itertools.product((2.0 ** -10, 0.25, 1.0, 64.0), (0, 16, 256, 4096), (0.0, 100.0, 10000.0)))   # radius, anchor distance in radii (0: one primitive), centre coordinate
rng = np.random.default_rng(21)


def stamp(raw, name):
    return os.path.join(raw, '%s_%s_%d.json' % (name, time.strftime('%Y%m%dT%H%M%S'), time.time_ns() % 1000000))


def launch(binp, rayfile, out, scene, extra):
    return B.launch(binp, ['file:' + rayfile, 'zero', out, '--scene', scene, '--warps', '1'] + extra)


def points(i):
    r, L, C = CONFIGS[i]
    p = [[C, C, C]] + ([[C + L * r, C + L * r, C + L * r]] if L else [])
    f = '%s/p%d.f32' % (TOP, i); np.array(p, np.float32).tofile(f)
    return 'pts:%s:%r' % (f, float(np.float32(r))), np.array(p, np.float32)


def quant_boxes(gas):
    d = open(gas, 'rb').read()
    root, = struct.unpack_from('<Q', d, 0x20); nn, = struct.unpack_from('<I', d, 0x58)
    assert nn == 1, nn
    org = np.array(struct.unpack_from('<3f', d, root + 4), np.float64); u = np.ldexp(1.0, np.array(list(d[root + 1:root + 4])) - 135)
    out = []
    for s in range(12):
        b = d[root + 0x20 + 8 * s: root + 0x28 + 8 * s]
        if b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0: continue
        lo = org + np.array(list(b[0:6:2])) * u; hi = org + (np.array(list(b[1:6:2])) + 1.0) * u
        out.append((lo, hi, b[7] & 0x3f))
    return out, u


def slab(o, d, tmin, tmax, lo, hi):
    """vectorised exact enough (float64) slab test; o, d (n, 3); lo, hi (n, 3) or (3,)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        a = (lo - o) / d; b = (hi - o) / d
    near = np.minimum(a, b); far = np.maximum(a, b)
    z = d == 0; inside = (o >= lo) & (o <= hi)
    near = np.where(z, np.where(inside, -np.inf, np.inf), near); far = np.where(z, np.where(inside, np.inf, -np.inf), far)
    return np.maximum(near.max(1), tmin) <= np.minimum(far.min(1), tmax)


def inflation(R, lo, hi, scale):
    """smallest d >= 0 with the ray hitting the box grown by d on every side (bisection; 0 if it hits the box)."""
    o, tmin, d, tmax = R[:, 0:3], R[:, 3], R[:, 4:7], R[:, 7]
    a = np.zeros(len(R)); b = np.full(len(R), scale)
    for _ in range(200):
        if slab(o, d, tmin, tmax, lo - b[:, None], hi + b[:, None]).all(): break
        b *= 4
    else: sys.exit('a ray no inflation can hit')
    for _ in range(90):
        m = 0.5 * (a + b); h = slab(o, d, tmin, tmax, lo - m[:, None], hi + m[:, None]); b = np.where(h, m, b); a = np.where(h, a, m)
    return np.where(slab(o, d, tmin, tmax, lo, hi), 0.0, b)


def box_rays(lo, hi, u):
    """rays (n, 8) float32 and a kind per ray, around the quantized box (lo, hi) of the target; u = cell size per axis."""
    c = 0.5 * (lo + hi); rows = []; kind = []
    def add(k, o, d, tmin=0.0, tmax=1e30): rows.append([*o, tmin, *d, tmax]); kind.append(k)
    steps = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 1024, 4096, 1 << 14, 1 << 16, 1 << 18]
    cells = [2.0 ** -k for k in range(14, -3, -1)]
    def outward(face, sign, g):   # float32 coordinate g outward: ('s', n) n float32 steps beyond the face rounded inward; ('c', f) f cells
        x = np.float32(face)
        if (x - face) * sign > 0: x = np.nextafter(x, np.float32(-sign * np.inf))   # start on or inside the face
        if g[0] == 'c': return np.float32(face + sign * g[1] * u[0])
        for _ in range(min(g[1], 64)): x = np.nextafter(x, np.float32(sign * np.inf))
        if g[1] > 64: x = np.float32(x + sign * (g[1] - 64) * np.spacing(np.float32(abs(face))))
        return x
    gaps = [('s', n) for n in steps] + [('c', f) for f in cells]
    for sign, face in ((1, hi[0]), (-1, lo[0])):
        for g in gaps:
            x = outward(face, sign, g)
            add('point', (x, c[1], c[2]), (0, 0, 1), 0.0, 1e-16)
            for D in (1.0, 256.0, 65536.0, 2.0 ** 24):
                add('axis%d' % int(np.log2(D)), (x, c[1] - D * u[1], c[2]), (0, 1, 0))
    for D in (1.0, 256.0, 65536.0):   # head on, stopping short of the face
        for g in cells:
            ox = np.float32(lo[0] - D * u[0]); end = np.float32(lo[0] - g * u[0] - float(ox))
            if end > 0: add('short%d' % int(np.log2(D)), (ox, c[1], c[2]), (1, 0, 0), 0.0, end)
    for D in (4.0, 256.0, 65536.0, 2.0 ** 20):   # oblique rays aimed at points just outside / inside the +x face
        for k in range(400):
            g = (-1 if k % 2 else 1) * 2.0 ** -rng.uniform(-1, 16)
            t = np.array([hi[0] + g * u[0], rng.uniform(lo[1], hi[1]), rng.uniform(lo[2], hi[2])])
            v = rng.normal(size=3); v[0] *= 0.2; v /= np.linalg.norm(v)
            add('obl%d' % int(np.log2(D)), t - v * D * u.max(), v)
    while len(rows) % 32: add('pad', c, (0, 0, 1), 0.0, 1e-16)
    return np.array(rows, '<f4'), np.array(kind)


def prepare(raw, i):
    sc, P = points(i)
    probe = '%s/probe%d.rays' % (TOP, i); np.zeros((32, 8), '<f4').tofile(probe)
    gas = '%s/g%d.gas' % (TOP, i)
    launch(S0, probe, stamp(raw, 'probe%d' % i), sc, ['--aabb', '--no-ttu', '--dump-gas', gas])
    boxes, u = quant_boxes(gas); os.remove(gas)
    r = np.float32(CONFIGS[i][0]); exact = (P[0] - r).astype(np.float64), (P[0] + r).astype(np.float64)
    # the slot holding primitive 0: the one containing its exact box (the anchor's box does not)
    mine = [b for b in boxes if np.all(b[0] <= exact[0]) and np.all(b[1] >= exact[1])]
    assert mine, 'no quantized slot contains the exact box'
    lo, hi, _ = min(mine, key=lambda b: np.prod(b[1] - b[0]))
    R, kind = box_rays(lo, hi, u)
    rf = '%s/box%d.rays' % (TOP, i); R.tofile(rf)
    return sc, rf, R.astype(np.float64), kind, lo, hi, u, exact, len(boxes)


def optix_accept(path):
    return np.array([0 in x[1:] for x in json.load(open(path))['islog']])


def box(raw):
    res = []
    for i, (r, L, C) in enumerate(CONFIGS):
        sc, rf, R, kind, lo, hi, u, exact, nslot = prepare(raw, i)
        out = stamp(raw, 'box%d' % i)
        launch(S0, rf, out, sc, ['--aabb', '--no-ttu'])
        acc = optix_accept(out)
        infl = inflation(R, lo, hi, float(u.max()))
        row = dict(i=i, r=r, L=L, C=C, cell=float(u[0]), width_cells=float((hi - lo)[0] / u[0]), ulp_at_face=float(np.spacing(np.float32(max(abs(hi[0]), abs(lo[0]))))),
                   builder_slack_cells=float(max((exact[0] - lo).max(), (hi - exact[1]).max()) / u[0]), builder_slack_abs=float(max((exact[0] - lo).max(), (hi - exact[1]).max())), kinds={})
        for k in sorted(set(kind) - {'pad'}):
            m = kind == k
            fn = int((~acc[m] & (infl[m] == 0)).sum()); extra = acc[m] & (infl[m] > 0); rej = ~acc[m] & (infl[m] > 0)
            row['kinds'][str(k)] = dict(n=int(m.sum()), exact_hits=int((infl[m] == 0).sum()), false_neg=fn, false_pos=int(extra.sum()),
                                        max_accepted=float(infl[m][extra].max()) if extra.any() else 0.0, min_rejected=float(infl[m][rej].min()) if rej.any() else None)
        res.append(row)
        pt = row['kinds']['point']
        print('box %2d r %-9g L %-4d C %-6g cell %-9.3g width %6.1f | point: fn %d, accepted up to %.3g (%.3g cells, %.3g ulp) | rays fn %d' %
              (i, r, L, C, row['cell'], row['width_cells'], pt['false_neg'], pt['max_accepted'], pt['max_accepted'] / row['cell'], pt['max_accepted'] / row['ulp_at_face'],
               sum(v['false_neg'] for k, v in row['kinds'].items() if k != 'point')), flush=True)
    json.dump(res, open(stamp(raw, 'boxsum'), 'x'), indent=1)


TTU_SET = [i for i, c in enumerate(CONFIGS) if c[0] in (0.25, 64.0) and c[1] in (0, 256)]


def ttu(raw):
    prepped = {i: prepare(raw, i) for i in TTU_SET}
    cases = [(S0, ['file:' + p[1], 'zero', stamp(raw, 's0_box%d' % i), '--scene', p[0], '--aabb', '--warps', '1']) for i, p in prepped.items()]
    os.environ['TTU_GPU'] = '1'
    print('stage 0 passed,', stagegate.suite(S1, cases, B.WRAP, env=B.T2.ENV), 'cases', flush=True)
    total = diff = 0
    for i, p in prepped.items():
        sc, rf, R = p[0], p[1], p[2]
        out = stamp(raw, 's1_box%d' % i); r3 = out[:-5] + '.r3'
        log = launch(S1, rf, out, sc, ['--aabb', '--dump-r3', r3])
        if 'ttu_one: no error' not in log: sys.exit('STOP: ' + out)
        mine = np.fromfile(r3, np.uint32) != 0; ox = optix_accept(out)
        assert len(mine) == len(R)
        d = int((mine != ox).sum()); total += len(R); diff += d
        print('ttu box %2d: %d rays, accept decisions differing from OptiX %d' % (i, len(R), d), flush=True)
    print('TTU against OptiX: %d of %d differ' % (diff, total))


# ---- triangles ----------------------------------------------------------------
def mesh(n, S, C, flat=False):
    g = np.random.default_rng(31)
    x, y = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing='ij')
    V = np.stack([x, y, np.zeros_like(x)], -1)
    if not flat:
        V[1:-1, 1:-1, :2] += g.uniform(-0.2, 0.2, (n - 1, n - 1, 2)); V[..., 2] = g.uniform(-0.15, 0.15, (n + 1, n + 1))
    V = (V * S + C).astype(np.float32)
    idx = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return V.reshape(-1, 3), F, idx


def tri_build():
    """the same checked stage 0 host beside the TRIANGLE device program (its closest hit returns the primitive index)."""
    d = TOP + '/tribin'; os.makedirs(d, exist_ok=True)
    for x in ('setup3_s0', 'setup3_s0.checked', 'setup3_s0.layout.json', 'words.txt'): shutil.copy(os.path.join(B.TOP, x), d)
    B.T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', '-I' + os.path.expanduser('~/optix_sdk/include'), '-o', d + '/setup3_dev.ptx', os.path.join(B.S3, 'setup3_dev.cu')])
    return d + '/setup3_s0'


def tri_launch(raw, name, V, F, o, d):
    mf = '%s/%s.tri' % (TOP, name); V[F].astype('<f4').tofile(mf)
    R = np.zeros((len(o), 8), '<f4'); R[:, 0:3] = o; R[:, 4:7] = d; R[:, 7] = 1e30
    rf = '%s/%s.rays' % (TOP, name); R.tofile(rf)
    ref = '%s/%s.ref' % (TOP, name); out = stamp(raw, name)
    launch(tri_build(), rf, out, 'tris:' + mf, ['--no-ttu', '--dump-ref', ref])
    a = np.fromfile(ref, np.uint32).reshape(-1, 8)
    for f in (ref, rf, mf, out): os.remove(f)
    assert len(a) == len(o)
    return a[:, 0] != 0, a[:, 2]


def tri(raw):
    n, NR, res = 64, 65536, []
    g = np.random.default_rng(32)
    for S, C, DS in itertools.product((2.0 ** -10, 1.0, 1024.0), (0.0, 1000.0, 1e6), (2.0, 100.0, 1e4)):
        if np.spacing(np.float32(C + n * S)) > S / 100: continue   # float32 cannot hold the mesh there
        V, F, idx = mesh(n, S, C)
        E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
        ij = np.stack(np.unravel_index(E, idx.shape), -1)   # (edges, 2 ends, 2)
        E = E[np.all((ij.min(1) >= 4) & (ij.max(1) <= n - 4), 1)]
        for target in ('edge', 'vertex'):
            if target == 'edge':
                e = E[g.integers(len(E), size=NR)]; w = g.uniform(0, 1, (NR, 1))
                T = V[e[:, 0]].astype(np.float64) * w + V[e[:, 1]].astype(np.float64) * (1 - w)
            else:
                T = V[idx[4:-4, 4:-4].reshape(-1)[g.integers((n - 7) ** 2, size=NR)]].astype(np.float64)
            th = g.uniform(0, np.radians(30), NR); ph = g.uniform(0, 2 * np.pi, NR)
            d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
            o = (T - d * DS * S).astype(np.float32); dd = T - o.astype(np.float64); dd /= np.linalg.norm(dd, axis=1)[:, None]
            hit, prim = tri_launch(raw, 'tri', V, F, o, dd.astype(np.float32))
            res.append(dict(case='jitter', S=S, C=C, D_over_S=DS, target=target, rays=NR, leaks=int((~hit).sum())))
            print('tri S %-9g C %-6g D/S %-6g %-6s leaks %d of %d' % (S, C, DS, target, (~hit).sum(), NR), flush=True)
    V, F, idx = mesh(n, 1.0, 0.0)   # control: every 100th triangle removed, rays at all centroids must leak exactly at the removed ones
    cen = V[F].astype(np.float64).mean(1); cen = cen[:len(cen) // 32 * 32]; keep = np.arange(len(F)) % 100 != 0
    hit, prim = tri_launch(raw, 'ctl', V, F[keep], (cen - [0, 0, 4]).astype(np.float32), np.tile([0, 0, 1], (len(cen), 1)).astype(np.float32))
    back = np.arange(len(F))[keep]
    res.append(dict(case='control', rays=len(cen), leaks=int((~hit).sum()), removed=int((~keep[:len(cen)]).sum()), wrong_prim=int((back[prim[hit]] != np.nonzero(hit)[0]).sum())))
    print('control', res[-1], flush=True)
    for S, C in ((1.0, 0.0), (1.0, 1024.0), (2.0 ** -6, 0.0), (1024.0, 0.0), (1.0, 2.0 ** 20)):   # exact lattice: vertices, edge and diagonal midpoints exactly representable
        V, F, idx = mesh(n, S, C, flat=True)
        k = np.arange(2, n - 2)
        X, Y = np.meshgrid(k, k, indexing='ij'); base = np.stack([X.ravel(), Y.ravel()], 1).astype(np.float64)
        for target, off in (('vertex', (0, 0)), ('edge_x', (0.5, 0)), ('edge_y', (0, 0.5)), ('diagonal', (0.5, 0.5))):
            T = (base + off) * S + C; m = len(T) // 32 * 32; T = T[:m]
            o = np.column_stack([T, np.full(m, C - 4 * S)]).astype(np.float32)
            assert np.array_equal(o[:, :2].astype(np.float64), T)
            hit, prim = tri_launch(raw, 'lat', V, F, o, np.tile([0, 0, 1], (m, 1)).astype(np.float32))
            P = V[F][prim[hit]].astype(np.float64)[:, :, :2]; q = T[hit]
            cr = np.stack([(P[:, (j + 1) % 3, 0] - P[:, j, 0]) * (q[:, 1] - P[:, j, 1]) - (P[:, (j + 1) % 3, 1] - P[:, j, 1]) * (q[:, 0] - P[:, j, 0]) for j in range(3)], 1)
            bad = int((~(np.all(cr >= 0, 1) | np.all(cr <= 0, 1))).sum())
            res.append(dict(case='lattice', S=S, C=C, target=target, rays=m, leaks=int((~hit).sum()), prim_not_touching=bad))
            print('lattice S %-9g C %-8g %-8s leaks %d of %d, reported triangle not touching the point %d' % (S, C, target, (~hit).sum(), m, bad), flush=True)
    json.dump(res, open(stamp(raw, 'trisum'), 'x'), indent=1)


if __name__ == '__main__':
    os.makedirs(TOP, exist_ok=True); os.makedirs(sys.argv[2], exist_ok=True)
    dict(box=box, tri=tri, ttu=ttu)[sys.argv[1]](sys.argv[2])

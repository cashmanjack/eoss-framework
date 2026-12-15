"""CPU lower bound of the node footprint of Memory_2's ray pools (no GPU): every internal node whose box a ray enters no later than its closest hit.

    footprint.py GAS TRIS        (GAS and triangles of soup:100000 as dumped by setup3 --dump-gas/--dump-tris)

A closest hit traversal cannot skip such a node, whatever its order, so the distinct count over the R rays is a lower bound on the distinct nodes fetched.
Node = 128 bytes (BVH_5/gas.py). Leaf data is not counted (its block layout is not used here); the entered leaf boxes are counted separately.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5')); sys.path.insert(0, os.path.join(HERE, '..', 'Memory_4'))
import gas  # noqa: E402
from prep import make_rays  # noqa: E402


def main(gp, tp):
    d = open(gp, 'rb').read(); T = np.fromfile(tp, np.float32).reshape(-1, 3, 3).astype(float)
    N = gas.walk(d); offs = list(N); idx = {o: i for i, o in enumerate(offs)}
    nbox = np.array([N[o]['box'] if N[o]['box'] else [(-1e30, 1e30)] * 3 for o in offs])
    par = np.array([idx[N[o]['parent']] if N[o]['parent'] is not None else -1 for o in offs])
    order = sorted(range(len(offs)), key=lambda i: N[offs[i]]['depth'])
    lbox, lpar = [], []
    for o in offs:
        for _, k, _, box in gas.slots(d, o):
            if k == 'leaf': lbox.append(box); lpar.append(idx[o])
    lbox = np.array(lbox); lpar = np.array(lpar)
    v0 = T[:, 0]; e1 = T[:, 1] - v0; e2 = T[:, 2] - v0
    def enter(box, o, inv, tmax):
        a = (box[:, :, 0] - o) * inv; b = (box[:, :, 1] - o) * inv
        t0 = np.minimum(a, b).max(1); t1 = np.maximum(a, b).min(1)
        return (t0 <= np.minimum(t1, tmax)) & (t1 >= 0)
    print('seed    R | distinct nodes   KB | per ray mean (min..max) | distinct leaf boxes entered')
    for sd in (2026, 2027):
        rays = make_rays(512, sd).astype(float)
        seen = np.zeros(len(offs), bool); lseen = np.zeros(len(lbox), bool); per = []
        for i in range(96):
            o, dr = rays[i, 0:3], rays[i, 4:7]
            p = np.cross(dr, e2); det = (e1 * p).sum(1)
            with np.errstate(divide='ignore', invalid='ignore'):
                iv = 1.0 / det; s = o - v0; u = (s * p).sum(1) * iv; q = np.cross(s, e1); v = (q * dr).sum(1) * iv; t = (e2 * q).sum(1) * iv
            ok = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
            th = t[ok].min() if ok.any() else 1e16
            inv = 1.0 / dr
            e = enter(nbox, o, inv, th)
            for j in order:
                if par[j] >= 0: e[j] &= e[par[j]]
                else: e[j] = True
            le = enter(lbox, o, inv, th) & e[lpar]
            seen |= e; lseen |= le; per.append(int(e.sum()))
            if i + 1 in (1, 4, 8, 16, 24, 32, 48, 96):
                print('%d %4d | %14d %5.1f | %6.1f (%d..%d) | %d' % (sd, i + 1, seen.sum(), seen.sum() * 128 / 1024, np.mean(per), min(per), max(per), lseen.sum()), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])

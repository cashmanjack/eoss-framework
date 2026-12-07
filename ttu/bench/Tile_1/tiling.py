"""Best disjoint box covering of the unit ball by k boxes (guillotine / k-d partitions of [-1, 1]^3, every leaf box = bounding box of ball and cell, so boxes are disjoint),
cut positions optimized (Powell), many random tree shapes. usage: tiling.py K SHAPES SEED OUT.json   (prints and writes volume ratio to the ball and to the cube; tiles in unit ball coordinates)"""
import json, math, random, sys
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
BALL = 4 / 3 * math.pi


def bbox(cell):
    """bounding box of ball (radius 1) and cell [(lo, hi) x 3], None if empty"""
    d = []
    for a in range(3):
        lo, hi = cell[a]; d.append(0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi)))
    out = []
    for a in range(3):
        m2 = sum(d[b] ** 2 for b in range(3) if b != a)
        if m2 >= 1: return None
        s = math.sqrt(1 - m2); lo = max(cell[a][0], -s); hi = min(cell[a][1], s)
        if lo > hi: return None
        out.append((lo, hi))
    return out


def leaves(shape, fr):
    """shape: list of (leaf index to split, axis) applied in order (leaf indices refer to the current leaf list); fr: cut fraction of each split"""
    cells = [[(-1.0, 1.0)] * 3]
    for (li, ax), f in zip(shape, fr):
        c = cells[li]; lo, hi = c[ax]; x = lo + f * (hi - lo)
        a = list(c); b = list(c); a[ax] = (lo, x); b[ax] = (x, hi); cells[li] = a; cells.append(b)
    return cells


def cost(fr, shape):
    tot = 0.0
    for c in leaves(shape, fr):
        b = bbox(c)
        if b: tot += (b[0][1] - b[0][0]) * (b[1][1] - b[1][0]) * (b[2][1] - b[2][0])
    return tot


def one(args):
    k, seed = args; r = random.Random(seed); shape = []
    for i in range(k - 1): shape.append((r.randrange(i + 1), r.randrange(3)))
    best = None
    for rep in range(3):
        x0 = np.array([r.uniform(0.2, 0.8) for _ in shape])
        res = minimize(cost, x0, args=(shape,), method='Powell', bounds=[(0.02, 0.98)] * len(shape), options=dict(maxiter=60, xtol=1e-4, ftol=1e-7))
        if best is None or res.fun < best[0]: best = (float(res.fun), list(map(float, res.x)))
    return best[0], shape, best[1]


if __name__ == '__main__':
    k, n, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with Pool(20) as p: res = p.map(one, [(k, seed * 100000 + i) for i in range(n)])
    res.sort(key=lambda t: t[0]); top = res[:5]
    # refine the best 5 with more Powell passes
    refined = []
    for v, shape, fr in top:
        r2 = minimize(cost, np.array(fr), args=(shape,), method='Powell', bounds=[(0.02, 0.98)] * len(shape), options=dict(maxiter=400, xtol=1e-6, ftol=1e-10)); refined.append((float(r2.fun), shape, list(map(float, r2.x))))
    refined.sort(key=lambda t: t[0]); v, shape, fr = refined[0]
    tiles = [bbox(c) for c in leaves(shape, fr)]; tiles = [t for t in tiles if t]
    print('k', k, 'shapes', n, 'best volume %.4f (ball %.4f, ratio to ball %.3f, to cube %.3f)' % (v, BALL, v / BALL, v / 8), 'distribution of the 5 best:', [round(t[0] / 8, 4) for t in refined], 'empty cells dropped:', k - len(tiles))
    json.dump(dict(k=k, volume=v, ratio_ball=v / BALL, ratio_cube=v / 8, shape=shape, cuts=fr, tiles=tiles), open(out, 'x'))

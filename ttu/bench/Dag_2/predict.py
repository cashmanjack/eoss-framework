"""Dag_2 CPU predictions per ray (no GPU). predict.py DUMP OUTDIR : for each edit, chooses a 32 ray set (+x rays, y z in the point cube) by category and writes
OUTDIR/rays_<edit>.bin (32 x 8 float32) and OUTDIR/pred_<edit>.json: per ray the control walk and the models A (repeat), B (dedupe), C (stored parent): offered record counts, nodes entered, status.
Private output (notes/dag2); only counts go into the public findings."""
import json, os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M
import edit as E

def read_sym(f):
    t = open(f).read().split(); return t[2], t[4], int(t[-1])   # path of the edited node, path of the source node, nint

def run(dump, out):
    d = open(dump, 'rb').read(); T0 = M.Tree(d); rng = np.random.default_rng(2026)
    summary = {}
    for kind in ('share', 'share2', 'share_leaf', 'base_internal', 'cycle_parent', 'cycle_root', 'cycle_self'):
        pk = [tuple(map(int, l.split())) for l in open('/dev/shm/dag2/pk_%s.txt' % kind)]
        T = M.Tree(d, pk); pa, pb, _ = read_sym('/dev/shm/dag2/pk_%s.txt.sym' % kind)
        oa, ob = T.off[pa], T.off[pb]
        def box(o): b = np.array(T.W[o]['box'], float); return b if b.size else None
        def sample(o, n):
            b = T0.W[o]['box']; b = np.array(b, float) if b is not None else np.array([[0, 1]] * 3, float)
            return [(rng.uniform(b[1, 0], b[1, 1]), rng.uniform(b[2, 0], b[2, 1])) for _ in range(n)]
        cands = sample(oa, 60) + sample(ob, 60) + [(rng.random(), rng.random()) for _ in range(40)]
        rows = []
        for y, z in cands:
            o = [-1, y, z]; dr = [1, 0, 0]
            c = T0.walk(o, dr, 'A'); ea = c[1]
            inA, inB = pa in ea, pb in ea
            rows.append(dict(y=y, z=z, cat=('both' if inA and inB else 'edited_only' if inA else 'source_only' if inB else 'neither'), ctl=len(c[0])))
        pick = []
        for cat in ('neither', 'source_only', 'edited_only', 'both'):
            sel = [r for r in rows if r['cat'] == cat][:8]; pick += sel
        # pad to 32 with the first rays of any category
        while len(pick) < 32: pick.append(rows[len(pick)])
        pick = pick[:32]
        rays = np.array([[-1, r['y'], r['z'], 0, 1, 0, 0, 1e16] for r in pick], '<f4')
        res = []
        for r, rr in zip(pick, rays):
            o = [float(rr[0]), float(rr[1]), float(rr[2])]; dr = [1.0, 0, 0]
            row = dict(cat=r['cat'], y=float(rr[1]), z=float(rr[2]))
            c = T0.walk(o, dr, 'A'); row['control'] = dict(offered=len(c[0]), nodes=len(c[1]))
            for m in 'ABC':
                w = T.walk(o, dr, m); row[m] = dict(offered=len(w[0]), nodes=len(w[1]), status=w[2], dup=len(w[0]) - len(set(w[0])), same_as_control=sorted(w[0]) == sorted(c[0]), recs=w[0] if w[2] == 'ok' and len(w[0]) <= 400 else None)
            res.append(row)
        rays.tofile('%s/rays_%s.bin' % (out, kind))
        json.dump(dict(kind=kind, edited=pa, source=pb, rows=res), open('%s/pred_%s.json' % (out, kind), 'w'))
        cats = {}
        for r in res: cats.setdefault(r['cat'], []).append(r)
        print(kind, 'edited', pa, 'source', pb)
        for cat, rs in cats.items():
            print('  %-11s n %d  control offered %s | A %s | B %s | C %s (cap %d)' % (cat, len(rs), [r['control']['offered'] for r in rs][:8], [r['A']['offered'] for r in rs][:8], [r['B']['offered'] for r in rs][:8], [r['C']['offered'] for r in rs][:8], sum(r['C']['status'] == 'cap' for r in rs)))

if __name__ == '__main__': run(sys.argv[1], sys.argv[2])

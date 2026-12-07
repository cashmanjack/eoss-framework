"""Tile_1 data: uniform 262,144 points (seeded numpy, unit cube, float32), Porto 1M (normalized file of the rgap runs, 2D, z = 0); boxes +-r in float32; 65,536 queries = first points.
usage: data.py OUTDIR   (writes uni_pts.f32 uni_boxes.f32 uni_q.f32 por_* and info.json; refuses to overwrite)"""
import json, os, sys
import numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True); info = {}
def save(name, arr):
    p = os.path.join(out, name)
    with open(p, 'xb') as f: f.write(np.ascontiguousarray(arr, np.float32).tobytes())
P = np.random.default_rng(12).random((262144, 3), dtype=np.float32); r = np.float32(0.021)
save('uni_pts.f32', P); save('uni_boxes.f32', np.concatenate([P - r, P + r], 1)); save('uni_q.f32', P[:65536]); info['uniform'] = dict(n=len(P), r=float(r), q=65536)
Q = np.loadtxt('/dev/shm/rgap/pts_porto.csv', delimiter=',', dtype=np.float64).astype(np.float32); r = np.float32(4.29e-6)
save('por_pts.f32', Q); save('por_boxes.f32', np.concatenate([Q - r, Q + r], 1)); save('por_q.f32', Q[:65536]); info['porto'] = dict(n=len(Q), r=float(r), q=65536, zmax=float(np.abs(Q[:, 2]).max()), range=float((Q.max(0) - Q.min(0)).max()))
json.dump(info, open(os.path.join(out, 'info.json'), 'x'), indent=1); print(info)

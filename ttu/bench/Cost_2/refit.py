"""Why did the par:N:s fit give 127 cycles per node? CPU only, on the Cost_1 raw files. refit.py notes/cost1"""
import glob, importlib.util, json, os, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('cost1', os.path.join(HERE, '..', 'Cost_1', 'run.py')); K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
raw = sys.argv[1]
D = []
for n in K.PARS:
    h = K.shape(raw, n)
    f = sorted(glob.glob('%s/s1_w1_par%ds_2*.json' % (raw, n)))
    if h['exact'] and f:
        D.append((n, h['nodes'], h['slots'], K.stats(f[-1])['lat']))
small = [d for d in D if d[2] == d[0] <= 12]
k1, q1 = np.polyfit([d[0] for d in small], [d[3] for d in small], 1)
wide = [d for d in D if d[1] == 1 and d[2] == 12]
k2, q2 = np.polyfit([d[0] for d in wide], [d[3] for d in wide], 1)
slot, base = k1 - k2, q1
print('one node, slots = triangles = 1..12 (%d scenes): %.1f per (slot + triangle), %.0f at zero' % (len(small), k1, q1))
print('one node, 12 slots, 12..59 triangles (%d scenes): %.1f per triangle' % (len(wide), k2))
print('so: leaf slot %.1f, triangle %.1f, one node plus fixed %.0f' % (slot, k2, base))
multi = [d for d in D if d[1] > 1]
extra = [(d[0], d[1], d[2], (d[3] - base - slot * d[2] - k2 * d[0]) / (d[1] - 1)) for d in multi]
for d, e in zip(multi, extra):
    print('  par:%-4d nodes %d slots %3d: measured %.0f, left over per EXTRA node %.0f' % (d[0], d[1], d[2], d[3], e[3]))
A = np.array([[1, d[1], d[2], d[0]] for d in D], float); b = np.array([d[3] for d in D])
c, res = np.linalg.lstsq(A, b, rcond=None)[0], None
cov = np.linalg.inv(A.T @ A) * ((b - A @ c) ** 2).sum() / (len(b) - 4)
print('four term fit: %s +- %s' % (np.round(c, 1), np.round(np.sqrt(np.diag(cov)), 1)))
print('correlation nodes vs slots %.3f, nodes vs triangles %.3f' % (np.corrcoef(A[:, 1], A[:, 2])[0, 1], np.corrcoef(A[:, 1], A[:, 3])[0, 1]))
fixed = np.linalg.lstsq(A[:, [0, 2, 3]], b - 302 * A[:, 1], rcond=None)[0]
r = b - 302 * A[:, 1] - A[:, [0, 2, 3]] @ fixed
print('node cost FIXED at 302: intercept %.0f, slot %.0f, triangle %.1f; largest residual %.0f (%.0f percent)' % (*fixed, np.abs(r).max(), 100 * np.abs(r / b).max()))

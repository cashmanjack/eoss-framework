"""Rebuild the 8 datasets of the fair table on a machine without triton's scratch, from the public sources, and check each against the hash committed by the blind pipeline runs
(model/blind/f245_*/predictions_*.json). The recipes are model/priorworks/prep_data.py and repro_arkade_prep.py; only the paths differ.
Usage: python3 model/diag/prep_tethys.py DOWNLOAD_DIR OUT_DIR"""
import os
os.environ.setdefault('OPENBLAS_CORETYPE', 'Haswell')   # F616: Glove 3D's PCA depends on the OpenBLAS kernels; must be set before numpy is imported
import sys, io, gzip, json, csv, zipfile, tarfile, glob, hashlib
import numpy as np
R, O = sys.argv[1] + '/', sys.argv[2] + '/'
H = os.path.dirname(os.path.abspath(__file__))
def save(name, p, sep):
    if not os.path.exists(O + name): np.savetxt(O + name, p, fmt='%.9g', delimiter=sep)
def ply(path, stride):
    with gzip.open(path, 'rb') as f:
        h = b''
        while not h.endswith(b'end_header\n'): h += f.readline()
        n = int([l for l in h.decode().split('\n') if l.startswith('element vertex')][0].split()[2])
        a = np.frombuffer(f.read(n * stride), np.uint8).reshape(n, stride)
    return np.ascontiguousarray(a[:, :12]).view('>f4').reshape(n, 3).astype(np.float32)
def quat(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def load(name, sep=None): return np.array(open(O + name).read().replace(',', ' ').split(), np.float64).reshape(-1, 3)
if not os.path.exists(O + '3droad.csv'): os.system('cp %s3droad.csv %s3droad.csv' % (R, O))
if not os.path.exists(O + 'uni1m.csv'): save('uni1m.csv', np.random.default_rng(11).random((1000000, 3)).astype(np.float32), ',')
if not os.path.exists(O + 'dragon.csv'): save('dragon.csv', ply(R + 'xyzrgb_dragon.ply.gz', 12), ',')
if not os.path.exists(O + 'bunny.csv'):
    tarfile.open(R + 'bunny.tar.gz').extractall(R + 'bunny_x'); d = R + 'bunny_x/bunny/data/'; pts = []
    for l in open(d + 'bun.conf'):
        t = l.split()
        if not t or t[0] != 'bmesh': continue
        with open(d + t[1]) as fp:
            for ln in fp:
                if ln.startswith('element vertex'): nv = int(ln.split()[2])
                if ln.startswith('end_header'): break
            v = np.array([[float(x) for x in fp.readline().split()[:3]] for _ in range(nv)])
        pts.append(v @ quat([float(x) for x in t[5:9]]).T + np.array(t[2:5], float))
    save('bunny.csv', np.vstack(pts).astype(np.float32), ',')
if not os.path.exists(O + 'porto1m.csv'):
    z = zipfile.ZipFile(R + 'porto.zip'); inner = zipfile.ZipFile(io.BytesIO(z.read('train.csv.zip'))); f = io.TextIOWrapper(inner.open(inner.namelist()[0]))
    rd = csv.reader(f); next(rd); pts = []; tot = 0
    for row in rd:
        for lon, lat in json.loads(row[-1]): pts.append((lon, lat, 0.0)); tot += 1
        if tot >= 1000000: break
    save('porto1m.csv', np.array(pts[:1000000]), ',')
def arkR(nm, p):
    q = p[np.random.default_rng(7).choice(len(p), 10000, replace=False)]; save('arkR_%s.txt' % nm, np.vstack([p, q]), ' ')
if not os.path.exists(O + 'arkR_gowalla.txt'):
    ids = set(); pts = []
    for l in gzip.open(R + 'loc-gowalla_totalCheckins.txt.gz', 'rt'):
        t = l.split('\t')
        if t[4] in ids: continue
        ids.add(t[4]); la, lo = np.deg2rad(float(t[2])), np.deg2rad(float(t[3])); pts.append((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))
    arkR('gowalla', np.array(pts))
if not os.path.exists(O + 'arkR_manuscript.txt'):
    save('manuscript.txt', ply(R + 'xyzrgb_manuscript.ply.gz', 15), ' '); arkR('manuscript', load('manuscript.txt'))
if not os.path.exists(O + 'arkR_glove3d.txt'):
    z = zipfile.ZipFile(R + 'glove.twitter.27B.zip'); rows = []
    for l in io.TextIOWrapper(z.open('glove.twitter.27B.25d.txt'), encoding='utf8'):
        t = l.rstrip('\n').rsplit(' ', 25)
        if len(t) == 26: rows.append([float(x) for x in t[1:]])
    a = np.array(rows); a -= a.mean(0); vt = np.linalg.svd(a.T @ a)[2]
    save('glove3d.txt', (a @ vt[:3].T).astype(np.float32), ' '); arkR('glove3d', load('glove3d.txt'))
for f in sorted(glob.glob(H + '/../blind/f245_*/predictions_*.json')):
    j = json.load(open(f)); h = hashlib.sha256(open(O + j['data'], 'rb').read()).hexdigest()[:12]
    print('%-20s %s %s' % (j['data'], h, 'MATCH' if h == j['sha256_prefix12'] else 'DIFFERS (want %s)' % j['sha256_prefix12']))

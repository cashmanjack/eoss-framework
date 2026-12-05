"""porto1m.csv from the UCI zip, the recipe of model/diag/prep_tethys.py; checks the committed hash. usage: porto.py porto.zip OUT.csv"""
import csv, glob, hashlib, io, json, os, sys, zipfile
import numpy as np
z = zipfile.ZipFile(sys.argv[1]); inner = zipfile.ZipFile(io.BytesIO(z.read('train.csv.zip'))); f = io.TextIOWrapper(inner.open(inner.namelist()[0]))
rd = csv.reader(f); next(rd); pts = []; tot = 0
for row in rd:
    for lon, lat in json.loads(row[-1]): pts.append((lon, lat, 0.0)); tot += 1
    if tot >= 1000000: break
np.savetxt(sys.argv[2], np.array(pts[:1000000]), fmt='%.9g', delimiter=',')
h = hashlib.sha256(open(sys.argv[2], 'rb').read()).hexdigest()[:12]
H = os.path.dirname(os.path.abspath(__file__))
for p in glob.glob(H + '/../../../model/blind/f245_*/predictions_*.json'):
    j = json.load(open(p))
    if j['data'] == 'porto1m.csv':
        print('porto1m.csv', h, 'MATCH' if h == j['sha256_prefix12'] else 'DIFFERS (want %s)' % j['sha256_prefix12']); break

# TrueKNN port run with rays along +x (twice), +y, +z, random; final neighbor lists compared with +x. 1M uniform and Porto, K 5 and 50, start radius by the paper rule (predictions_priorworks.md).
import json, os, re, sys, time
import numpy as np
ROOT = os.path.normpath(os.path.dirname(os.path.abspath(__file__)) + '/../../..'); sys.path.insert(0, ROOT + '/ttu/bench/Base_1')
os.environ['BASE_GPU'] = '1'
import base_common as B
D = '/var/tmp/cashman3_tk/tkdir'; HERE = D; TS = time.strftime('%Y%m%dT%H%M%S')
DT = np.dtype([('ind', '<i4'), ('dist', '<f4'), ('nn', '<i4'), ('pad', '<i4'), ('isect', '<i8')])
DATA = dict(uni1m=('/dev/shm/priorfix/uni1m.csv', '0.001834'), porto1m=('/dev/shm/boxcost/porto1m.csv', '0.000009'))
N = 1000000
res = []
for name, (path, r0) in DATA.items():
    for k in (5, 50):
        L = {}; row = dict(data=name, k=k, r0=r0, input=B.file_info(path), runs={})
        for lab, d in (('x', 0), ('x2', 0), ('y', 1), ('z', 2), ('rand', 3)):
            fb = '%s/fb_%s_%d_%s_%s.bin' % (D, name, k, lab, TS); tf = fb + '.t'
            p = B.run(['%s/bin/tk_d%d' % (D, d), path, str(N), '3', r0, str(k), tf], D, B.env(extra={'TK_FB': fb}), 900)
            open('%s/%s_k%d_%s_%s.log' % (HERE, name, k, lab, TS), 'x').write(p['stdout'] + p['stderr'])
            if p['rc'] != 0 or not os.path.exists(fb): sys.exit('STOP %s %d %s rc %d %s' % (name, k, lab, p['rc'], p['stderr'][-1500:]))
            a = np.fromfile(fb, DT); assert len(a) == N * k
            a = a.reshape(N, k); L[lab] = (a['ind'].copy(), a['dist'].copy())
            left = [int(v) for v in re.findall(r'points left (\d+)', p['stdout'])]
            row['runs'][lab] = dict(rounds=len(left), left=left, wall_s=p['wall_s'], empty_slots=int((a['ind'] < 0).sum()))
            os.remove(fb); os.remove(tf)
        xi, xd = L['x']; xs = np.sort(xi, 1); xds = np.sort(xd, 1)
        diffd = {}; diffi = {}
        for lab in ('x2', 'y', 'z', 'rand'):
            i, d = L[lab]
            diffd[lab] = (np.sort(d, 1) != xds).any(1); diffi[lab] = (np.sort(i, 1) != xs).any(1)
            row['runs'][lab].update(differ_distances=int(diffd[lab].sum()), differ_index_set=int(diffi[lab].sum()), differ_index_only=int((diffi[lab] & ~diffd[lab]).sum()))
        for key, m in (('any_dir_distances', diffd), ('any_dir_index_set', diffi)):
            row[key] = int((m['y'] | m['z'] | m['rand']).sum())
        res.append(row)
        print(name, k, json.dumps({l: {kk: v for kk, v in r.items() if kk != 'left'} for l, r in row['runs'].items()}), 'any', row['any_dir_distances'], row['any_dir_index_set'], flush=True)
with open('%s/result_%s.json' % (HERE, TS), 'x') as f:
    json.dump(res, f, indent=1)

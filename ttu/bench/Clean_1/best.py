"""CLOVER fair table with RTNN at the fastest exact setting of F623 (predictions: model/predictions_next4.md section 3). GPU 1, OptiX and CPU only. Raw on local scratch.
Per cell: partitioning and GAS sort off (the table's setting), F623's choice, and where that choice uses default (approximate) partitioning also the same with -a 0;
clean build, 3 interleaved timed runs each, then one check run per setting with every query's list scored.    /usr/bin/python3 -I best.py run | report FILE"""
import glob, importlib.util, json, os, re, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sp = importlib.util.spec_from_file_location('clean', os.path.join(HERE, 'run.py')); C = importlib.util.module_from_spec(sp); sp.loader.exec_module(C)
fr, RAW, med = C.fr, C.RAW, st.median
SET = {'p0s0': ['-p', '0', '-s', '0'], 'p1s2a0': ['-p', '1', '-s', '2', '-a', '0'], 'p1s2': ['-p', '1', '-s', '2'], 'p0s2': ['-p', '0', '-s', '2']}
CHOICE = {('uni1m', 5): 'p0s0', ('uni1m', 50): 'p0s0', ('uni1m', 128): 'p0s0', ('porto1m', 5): 'p1s2a0', ('porto1m', 50): 'p0s2', ('porto1m', 128): 'p1s2',
          ('arkR_gowalla', 5): 'p1s2a0', ('arkR_gowalla', 50): 'p1s2', ('arkR_gowalla', 128): 'p1s2'}   # model/next3/results.md, column "fastest exact", knn rows
SCOPE = ('sort and/or partition queries', 'create and upload geometry', 'search compute', 'initial traversal', 'gas-sort queries init', 'gas-sort queries', 'gather queries')
NOTIN = ('total search time', 'batch search time', 'result copy D2H', 'sort points', 'upload points and/or queries', 'filter queries', 'create data structures', 'create context', 'create pipeline', 'create SBT')


def timers(t):
    p = {}
    for m in re.finditer(r'time ([^:\n]+?): ([0-9.eE+-]+) ms', t):
        k = m[1].strip(); p[k] = p.get(k, 0.0) + float(m[2])
    return p


def settings(cell):
    c = CHOICE[cell]
    return list(dict.fromkeys(['p0s0', c] + (['p1s2a0'] if c == 'p1s2' else [])))


def run():
    from scipy.spatial import cKDTree
    os.makedirs(RAW + '/out', exist_ok=True); os.makedirs(C.S, exist_ok=True)
    prep = json.load(open(sorted(glob.glob(os.path.join(ROOT, 'notes', 'q40', 'fair_prep_*.json')))[-1])); TS = C.stamp()
    fo = open('%s/best_%s.jsonl' % (RAW, TS), 'x'); loaded = {}
    for (ds, K) in CHOICE:
        info = prep[ds]; orig = fr.D + info['file']; f = fr.D + (ds.replace('arkR_', 'arkRc_') + '.csv') if ds.startswith('arkR') else orig
        if ds not in loaded:
            pts = np.array(open(orig).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32)
            loaded[ds] = (pts, cKDTree(pts.astype(np.float64)), pts[np.lexsort(pts.T)])
        pts, tree, ss = loaded[ds]; r = info['r99'][str(K)]; base = ['-f', f, '-sm', 'knn', '-r', repr(r), '-k', str(K), '-m', '0', '-d', '0']
        c = dict(ds=ds, K=K, choice=CHOICE[(ds, K)], settings={s: dict(runs=[]) for s in settings((ds, K))})
        for i in range(3):
            for s in settings((ds, K)):
                out = '%s/out/best_%s_k%d_%s_%d_%s.txt' % (RAW, ds, K, s, i, TS)
                rc, _ = fr.run([C.clean(K)] + base + SET[s], out, 900, cwd=os.path.dirname(C.clean(K)))
                t = open(out).read()
                if rc: c['settings'][s]['failed'] = rc; continue
                c['settings'][s]['runs'].append(timers(t))
        for s in settings((ds, K)):
            if c['settings'][s].get('failed'): print('%s K %d %s FAILED rc %d' % (ds, K, s, c['settings'][s]['failed']), flush=True); continue
            pre = '%s/best_%s_k%d_%s' % (C.S, ds, K, s)
            C.one(C.clean(K), base + SET[s] + ['-c', '1'], '%s/out/best_%s_k%d_%s_check_%s.txt' % (RAW, ds, K, s, TS), 1800, env=dict(fr.ENV, RTNN_NBOUT=pre))
            c['settings'][s]['exact'] = C.exactness(pre, tree, ss, len(pts), K, r)
            for x in glob.glob(pre + '_*'): os.remove(x)
            runs = c['settings'][s]['runs']; e = c['settings'][s]['exact']
            unknown = sorted({k for x in runs for k in x} - set(SCOPE) - set(NOTIN))
            print('%-13s K %-3d %-7s scope %.1f ms (total less copy %.1f) | batches %d | full lists exact %d/%d, short %d/%d%s' % (ds, K, s, med(sum(x.get(k, 0) for k in SCOPE) for x in runs),
                  med(x['total search time'] - x.get('result copy D2H', 0) for x in runs), e['batches'], e['full_exact'], e['full'], e['short_exact'], e['short'], ' | timers not classified %s' % unknown if unknown else ''), flush=True)
        fo.write(json.dumps(c) + '\n'); fo.flush()


if __name__ == '__main__':
    run()

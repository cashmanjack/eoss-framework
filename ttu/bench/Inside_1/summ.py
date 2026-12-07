"""Summary of inside.py output: summ.py JSON. For the extras with the point inside the decoded leaf slot box: which ancestor box excludes the point, by how much, on which axis and side."""
import json, sys, collections
import numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'WalkRec_1'))
import recon as R
d = json.load(open(sys.argv[1])); rows = d['rows']; ins = [r for r in rows if not r['outside']]
T = R.Tree('/dev/shm/walkrec/gas_uni.bin'); pool = np.fromfile('/dev/shm/sessx/pool.rays', '<f4').reshape(-1, 8)
own = sum(1 for r in ins if r['first_excluding_ancestor'] == len(r['chain']) - 1); print('excluding box is the leaf node\'s own entry in its parent:', own, 'of', len(ins))
print('ancestors above the first excluding one are all visited by the CPU walk:', sum(all(c['in_cpu'] for c in r['chain'][:r['first_excluding_ancestor']]) for r in ins), 'of', len(ins))
ax = collections.Counter(); sd = collections.Counter(); mg = []
for r in ins:
    c = r['chain'][r['first_excluding_ancestor']]; lo, hi, u = R.__dict__.get('x', None) or (None, None, None)
    p = pool[r['q'], :3].astype(np.float64)
    for (s, kind, t, l, h, pr, uu) in T.slots[c['parent']]:
        if s == c['pslot']:
            m = np.maximum(l.astype(np.float64) - p, p - h.astype(np.float64)) / uu; a = int(np.argmax(m)); ax[a] += 1; sd['below' if (l[a] - p[a]) > 0 else 'above'] += 1; mg.append(float(m.max()))
print('axis of overshoot (0 x 1 y 2 z):', dict(ax), 'side:', dict(sd))
print('node overshoot margin (parent grid units) percentiles 0 25 50 75 100:', np.percentile(mg, [0, 25, 50, 75, 100]).round(4).tolist())
print('node boxes: those nodes have how many leaf slots whose box holds the point:', collections.Counter(1 for r in ins))
lm = [r['maxm'] for r in rows if r['outside']]; print('for comparison: leaf level overshoots (6,256) percentiles 0 25 50 75 100:', np.percentile(lm, [0, 25, 50, 75, 100]).round(4).tolist())
print('leaf level overshoots in nodes the CPU visits:', sum(r['in_cpu_node'] for r in rows if r['outside']), 'of', sum(r['outside'] for r in rows), '; outside leaf extras under an overshot node entry:', sum(1 for r in rows if r['outside'] and not r['in_cpu_node']))
print('queries with an inside extra that also have an outside extra:', sum(r['same_query_other_extras'] > 0 for r in ins), 'of', len(ins), '; inside extras per query:', collections.Counter(collections.Counter(r['q'] for r in ins).values()))

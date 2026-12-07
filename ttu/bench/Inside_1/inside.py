"""F661's 65 extra leaf slots whose decoded box contains the query point (uniform 1M, 40,960 queries, +z). CPU only, no GPU.
    inside.py WORDS.npz OUT.json
For each extra slot (in the unit's answers, not in the exact CPU walk) with the point inside the decoded slot box: slot index, node level, margins to every face of the slot box (grid units),
margins of every ancestor slot box (node entry in its parent) and of the leaf's own node, whether the CPU walk visits the leaf's node, and per query the other extras."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'WalkRec_1'))
import recon as R  # noqa: E402


def slot_box(T, n, s):
    for (ss, kind, t, lo, hi, pr, u) in T.slots[n]:
        if ss == s: return lo.astype(np.float64), hi.astype(np.float64), u
    raise KeyError


def margin_units(lo, hi, u, p):
    """signed margin per axis in grid units: >0 outside (distance beyond the nearest face), <=0 inside (minus distance to the nearest face)"""
    out = np.maximum(lo - p, p - hi) / u
    return out


def main(wf, outf):
    sys.argv = ['recon', 'uni', wf]
    T, res = R.main()
    rows = []; allex = []; nq_ext = 0
    for r in res:
        Sw, Sc, p = r['Sw'], r['Sc'], r['pt']
        if not (R.is_subseq(Sc, Sw) and Sw != Sc): continue
        ex = [s for s in Sw if s not in set(Sc)]; nq_ext += 1
        cpu_nodes = set(r['Nc'])
        for s in ex:
            lo, hi, u = T.slot_box[s]; m = np.maximum(lo.astype(np.float64) - p, p - hi.astype(np.float64)); mu = m / u
            n = T.slot_node[s]
            rec = dict(q=r['q'], slot=int(s), node=int(n), prims=int(T.slot_prims[s]), outside=bool(m.max() > 0), in_cpu_node=bool(n in cpu_nodes))
            # slot index inside the node
            rec['slot_idx'] = [k for (k, kind, t, lid, _, _) in T.lids[n] if lid == s][0]
            rec['n_slots_node'] = len(T.lids[n]); rec['level'] = len(T.ancestors(n)) - 1
            rec['margin_units'] = mu.tolist(); rec['maxm'] = float(mu.max())
            # nearest face distance (inside case): min over axes of min(p-lo, hi-p) in grid units
            rec['near_face_units'] = float(np.min(np.minimum((p - lo) / u, (hi - p) / u)))
            # ancestors: node a's entry in its parent is slot box (pslot)
            anc = T.ancestors(n); chain = []
            for a in anc[1:]:
                pn, ps = T.par[a], T.pslot[a]; l2, h2, u2 = slot_box(T, pn, ps); mm = (np.maximum(l2 - p, p - h2) / u2)
                chain.append(dict(node=int(a), parent=int(pn), pslot=int(ps), margin=float(mm.max()), inside=bool(mm.max() <= 0), in_cpu=bool(a in cpu_nodes)))
            rec['chain'] = chain
            rec['first_excluding_ancestor'] = next((i for i, c in enumerate(chain) if not c['inside']), None)
            rec['same_query_other_extras'] = len(ex) - 1
            allex.append(rec)
    json.dump(dict(rows=allex, queries_with_extras=nq_ext, n_queries=len(res)), open(outf, 'x'), indent=0)
    ins = [a for a in allex if not a['outside']]
    print('queries', len(res), 'with extras only', nq_ext, 'extra slots', len(allex), 'outside', sum(a['outside'] for a in allex), 'inside', len(ins))


if __name__ == '__main__': main(*sys.argv[1:3])

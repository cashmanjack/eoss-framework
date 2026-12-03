"""Trav_commit: observed answers against the predictions. check.py RAW  (CPU only).
Order inside a leaf slot is not predicted: a leaf's reported triangles must be consecutive, and every triangle of a visited leaf that was not reported
must be at or beyond the tmax in force."""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import tree, rays, tri_t, entry, answers, SCENES  # noqa: E402
import json  # noqa: E402


def consistent(root, tris, ray, commit, seen, keep=lambda i: True):
    """seen: prim indices in the order returned. keep(i): False for triangles a cull flag removes."""
    st = dict(tmax=ray[3], k=0, ok=True)

    def rec(node):
        if node and node[0] == 'leaf':
            hits = {i: tri_t(tris[i], ray)[0] for i in node[1] if tri_t(tris[i], ray) and keep(i)}
            while st['k'] < len(seen) and seen[st['k']] in hits:
                i = seen[st['k']]
                if not hits[i] < st['tmax']:
                    st['ok'] = False
                if commit == 'near':
                    st['tmax'] = hits[i]
                elif commit.startswith('fix:'):
                    st['tmax'] = float(commit[4:])
                del hits[i]; st['k'] += 1
            if any(t < st['tmax'] - 1e-4 for t in hits.values()):
                st['ok'] = False
            return
        kids = [(entry(b, ray), s, c) for s, b, c in node]
        for e, _, c in sorted((k for k in kids if k[0] is not None), key=lambda x: x[:2]):
            if e <= st['tmax']:
                rec(c)
    rec(root)
    return st['ok'] and st['k'] == len(seen)


def closest(tris, ray, keep=lambda i: True):
    h = [(tri_t(t, ray)[0], i) for i, t in enumerate(tris) if tri_t(t, ray) and keep(i)]
    return min(h)[1] if h else None


def main(raw):
    for f in sorted(glob.glob(raw + '/s1_*_32_*.json')):
        _, flag_geom = os.path.basename(f).split('s1_', 1)
        scene = next(s for s in SCENES if '_32_%s_2' % s.replace(':', '_') in os.path.basename(f))
        flag = next(x for x in sorted(__import__('run').FLAGS, key=len, reverse=True) if flag_geom.startswith(x + '_'))
        geom, commit = flag_geom[len(flag) + 1:].split('_')[:2]
        commit = commit.replace('fix', 'fix:') if commit.startswith('fix') else commit
        j = json.load(open(f))
        tris, root = tree(raw, geom, scene)
        R, A = rays(scene), answers(j)
        front = lambda ray: (lambda i: tri_t(tris[i], ray)[1])
        res = dict(order=0, closest_last=0, closest_first=0, sign=set(), n=set())
        for lane in range(32):
            ray = R[lane]
            h = [a for a in A[lane] if a['hit']]
            seen = [a['prim'] for a in h]
            res['n'].add(len(h)); res['sign'] |= {a['cand'] for a in h}
            keep = lambda i: True
            if flag == 'CULL_BACK':
                keep = front(ray)
            if flag == 'CULL_FRONT':
                keep = lambda i, r=ray: not tri_t(tris[i], r)[1]
            if (flag == 'CULL_OPAQUE' and geom == 'opaque') or (flag == 'CULL_NON_OPAQUE' and geom == 'nonop'):
                keep = lambda i: False
            res['order'] += consistent(root, tris, ray, commit, seen, keep)
            if seen:
                res['closest_last'] += seen[-1] == closest(tris, ray, keep) and (len(seen) > 0)
                res['closest_first'] += seen[0] == closest(tris, ray, keep)
            else:
                res['closest_last'] += closest(tris, ray, keep) is None
        cyc = sorted(a['cyc'] for L in A for a in L[:1] if a['cyc'])
        print('%-15s %-6s %-7s %-12s answers with a hit per lane %-12s candidate bit %-6s | candidate list = F520 order with this commit rule (and cull) %2d/32 | last = closest %2d, first = closest %2d | first session median cycles %d'
              % (flag, geom, commit, scene, sorted(res['n'])[:4], sorted(res['sign']), res['order'], res['closest_last'], res['closest_first'], cyc[len(cyc) // 2] if cyc else 0))


if __name__ == '__main__':
    main(sys.argv[1])

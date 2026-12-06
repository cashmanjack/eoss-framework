"""first answer of every lane: the exact walk's stack (top first, N = waiting node, i = waiting leaf item, number = depth) against the climb flag."""
import collections, glob, json, os, sys
os.environ['CLIMB_GRID'] = '1'
sys.argv = ['x', 'none']
import climb as CL
from climb import trees, RM
F = CL.trees_(); R = trees.rays()


def walk_stacks(t, ray):
    """list of (records returned so far, stack top first) after every leaf slot"""
    out = []; st = [('n', t, 0)]; got = 0
    while st:
        k, v, d = st.pop()
        if k == 'l':
            got += len(v.labels); out.append((got, ' '.join('%s%d' % ('N' if kk == 'n' else 'i', dd) for kk, _, dd in reversed(st)))); continue
        for _, c in reversed(RM.kids_in_order(v, ray)): st.append(('n', c, d + 1) if isinstance(c, trees.Node) else ('l', c, d + 1))
    return out


def main(files):
    tab = collections.defaultdict(collections.Counter)
    for jf in files:
        name = os.path.basename(jf).split('_')[2]; t = F[name]; j = json.load(open(jf))
        for lane, w in enumerate(j['cands'][0]['lanes']):
            A = [w[i:i + 13] for i in range(0, len(w), 13)]; ws = walk_stacks(t, R[lane]); got = 0; prevflag = 0
            for ai, a in enumerate(A):
                if a[0]: got += a[2] & 63
                words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]
                first = next((hi for lo, hi in words if lo or hi), None)
                if first is None: break
                s = [x for x in ws if x[0] == got]
                fl = first >> 31
                if s and not prevflag: tab[s[0][1]][fl] += 1      # states reached while the flag was still clear (history clean) or the first set
                prevflag = fl
                if fl: break
    return tab


if __name__ == '__main__':
    files = sorted(f for f in glob.glob(CL.RAW + '/s1_none_*.json'))
    tab = main(files)
    mixed = [k for k, v in tab.items() if len(v) > 1]
    for k in sorted(tab, key=lambda s: (len(s.split()), s)): print('%-60s clear %3d set %3d' % (k, tab[k][0], tab[k][1]))
    print('states with both outcomes:', mixed)


def who(state, files):
    for jf in files:
        name = os.path.basename(jf).split('_')[2]; t = F[name]; j = json.load(open(jf))
        for lane, w in enumerate(j['cands'][0]['lanes']):
            A = [w[i:i + 13] for i in range(0, len(w), 13)]; ws = walk_stacks(t, R[lane]); got = 0; prevflag = 0
            for ai, a in enumerate(A):
                if a[0]: got += a[2] & 63
                words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]
                first = next((hi for lo, hi in words if lo or hi), None)
                if first is None: break
                s = [x for x in ws if x[0] == got]; fl = first >> 31
                if s and not prevflag and s[0][1] == state: print(name, 'lane', lane, 'answer', ai, 'flag', fl, 'ray', R[lane][0][:1], R[lane][2][:1], R[lane][1], R[lane][3] if R[lane][3] < 1e10 else '')
                prevflag = fl
                if fl: break

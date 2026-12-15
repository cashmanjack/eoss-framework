"""Two process tree path proof (Jack, 2026-12-15, offline): pathproof.py DIR   (DIR: two q1_run.py runs procA, procB of the same rays with --dump-gas '{stage}.gas').

Compares, lane by lane: the trees (same set of root paths, same slots, kinds and boxes at every path), the first session's pending pointers as root paths with their
counts and depths (mem5_check canonical form), the number of sessions, every later round's answer words and flag bits, and the final answers (and OptiX, check.json)."""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mem5_check as mc  # noqa: E402
gas = mc.gas


def main(D):
    f = lambda p, s: glob.glob(os.path.join(D, '%s_*%s' % (p, s))); J, T, C = {}, {}, {}
    for p in ('procA', 'procB'):
        J[p] = json.load(open(f(p, '_s1.json')[0])); T[p] = mc.Tree(J[p], f(p, '_s1.gas')[0]); C[p] = json.load(open(f(p, '_check.json')[0]))
    a, b = T['procA'], T['procB']; A, B = J['procA'], J['procB']
    ok = True
    def say(name, good, text):
        nonlocal ok; ok &= bool(good); print('%-4s %-48s %s' % ('ok' if good else 'FAIL', name, text))
    pa = {v: k for k, v in a.path.items()}; pb = {v: k for k, v in b.path.items()}
    say('same set of root paths', set(pa) == set(pb), '%d and %d nodes' % (len(pa), len(pb)))
    sl = lambda t, o: [(s, k, box) for s, k, _, box in gas.slots(t.d, o)]
    nbad = sum(sl(a, pa[k]) != sl(b, pb.get(k, 0)) for k in pa)
    say('slots, kinds and boxes equal at every path', nbad == 0, '%d differ; %d nodes sit at different offsets' % (nbad, sum(pa[k] != pb.get(k) for k in pa)))
    say('OptiX references equal', A['ref'] == B['ref'], '')
    diffs, raw_equal_lanes, depths = [], 0, {}
    for i, (x, y) in enumerate(zip(A['out'], B['out'])):
        cx, cy = a.canon(x), b.canon(y); d = mc.diff(cx, cy)
        if d: diffs.append((i, d))
        raw_equal_lanes += x == y
        nx = [len(v[1]) for _, v in cx if isinstance(v, tuple) and v[0] == 'node']; ny = [len(v[1]) for _, v in cy if isinstance(v, tuple) and v[0] == 'node']
        if nx != ny: diffs.append((i, 'counts or depths %s %s' % (nx, ny)))
        for dd in nx: depths[dd] = depths.get(dd, 0) + 1
    say('first session: pending work equal as root paths', not diffs, '32 lanes, %d node pointers, depths %s; raw registers equal on only %d lanes%s' % (sum(depths.values()), dict(sorted(depths.items())), raw_equal_lanes, '; %s' % diffs[:3] if diffs else ''))
    qa, qb = A['sm75_queries'], B['sm75_queries']
    say('sessions per lane equal', qa == qb, 'max %d' % max(map(abs, qa)))
    ra, rb = A['sm75_resume'], B['sm75_resume']
    rows = lambda r: [[None if l is None else (l[0], l[1], l[2], l[3], l[4], l[5] & ~0x1ff, l[6]) for l in x['lanes']] for x in r]
    say('every later round: answers and flag bits equal', len(ra) == len(rb) and rows(ra) == rows(rb), '%d rounds' % len(ra))
    say('final answers equal', A['sm75_best'] == B['sm75_best'], '')
    for p in C:
        say('%s final answers vs OptiX and CPU' % p, C[p]['ok'] and not C[p]['bad_optix'] and not C[p]['bad_cpu'], '%d hits, bad %d' % (C[p]['optix_hits'], len(C[p]['bad_optix'])))
    # the comparison itself must be able to fail: move one pending pointer to a sibling node and flip one bit elsewhere
    i, lo = next((i, lo) for i, o in enumerate(A['out']) for lo in (46, 48, 50, 52) if a.canon_pair(o, lo, 7)[0] == 'node')
    x = list(A['out'][i]); x[lo] ^= 1
    say('control: pointer moved by 128 bytes is caught', mc.diff(a.canon(x), b.canon(B['out'][i])) == ['R%d:R%d' % (lo, lo + 1)], 'lane %d' % i)
    x = list(A['out'][i]); x[41] ^= 1
    say('control: last bit of t is caught', mc.diff(a.canon(x), b.canon(B['out'][i])) == ['R41'], 'lane %d' % i)
    print('PROOF PASSED' if ok else 'PROOF FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main(sys.argv[1])

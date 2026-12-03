"""Trav_sem malformed trees: observed sequences against the rules, and the F521 resume reading on them. mal_analyze.py RAWDIR  (CPU only)."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trees, trees_mal, mal, resume_model as M  # noqa: E402

NAMES = ['c_depth2', 'c_depth4', 'g_flat', 'g_first', 'g_ties', 'g_two', 'g_depth4', 'g_wide3', 'o_partial', 'o_after', 'o_before', 'o_side', 'o_inner', 'o_shuffle']


def main(raw):
    tot = dict(answers=0, list=0, climb=0, climb_if_bit31=0, need=0)
    for name in NAMES:
        t, R, _, _ = mal.tree_and_rays(name)
        j = json.load(open(sorted(glob.glob('%s/s1_32_%s_2*.json' % (raw, name)))[-1]))
        S = mal.sequences(j, t, 32)
        line = '%-10s own box rule %2d / 32' % (name, sum(s == trees.predict(t, r) for s, r in zip(S, R)))
        if name.startswith('o_'):
            line += ' | clip by ancestors %2d | declared inner boxes ignored %2d | a candidate twice in one traversal: %d rays' % (
                sum(s == trees_mal.predict_variant(t, r, 'clip') for s, r in zip(S, R)), sum(s == trees_mal.predict_variant(t, r, 'flat') for s, r in zip(S, R)),
                sum(len(set(s)) != len(s) for s in S))
        g, root_off = int(j['gas'], 16) & 0xffffffff, int(j['root_off'], 16)
        recs, idx = trees.compile_tree(t)[1], M.index(t)
        n = ok = 0
        for lane, w in enumerate(j['cands'][0]['lanes']):
            want, got = trees.predict(t, R[lane]), []
            for i in range(0, len(w), 13):
                a = w[i:i + 13]
                if a[0]:
                    off = ((((a[4] << 32) | a[3]) * 8) - int(j['gas'], 16) - 384) // 8
                    got += recs[off: off + (a[2] & 63)]
                words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]
                first = next((hi for lo, hi in words if lo or hi), 0)
                res = {}
                for m in ('list', 'climb', 'climb_if_bit31'):
                    try:
                        res[m] = M.decode(words, R[lane], idx, recs, g, root_off, m == 'climb' or (m != 'list' and first >> 31 == 1))[0]
                    except (ValueError, AssertionError, IndexError):
                        res[m] = None
                    tot[m] += res[m] == want[len(got):]
                n += 1; tot['answers'] += 1; tot['need'] += res['list'] != want[len(got):]
                ok += res['climb_if_bit31'] == want[len(got):]
        print(line + ' | resume words rebuilt %d / %d' % (ok, n))
    print('all:', tot)


if __name__ == '__main__':
    main(sys.argv[1])

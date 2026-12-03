"""F521 offline: can the remaining candidates after every answer be rebuilt from the four returned words plus the tree in memory?

    resume_model.py RAWDIR [--show]     CPU only, reads the raw files of the F520 runs, writes nothing.

Reading of the words (hypothesis, found by inspection of the same files, so this is a fit and not a blind test):
  leaf header  (hi bit 28 set): low word = address of a record / 8; the items after it name records base + signed offset
  leaf item    (hi bits 31:16 = 0x0050): low word = entry distance (float); hi bits 14:11 = record count, bits 10:0 = signed record offset from the header
  node entry   (hi bits 23:16 = 0x48): low word = node address >> 7; hi bits 15:10 = cursor (slot of the last child taken, 16 = none)
Models of what follows after the listed words:
  list    nothing
  climb_if_bit31   climb only when the first returned word has bit 31 set
  climb   from the LAST node entry, go up the parent chain stored in the node (+0x18, own slot in +0x10 bits 63:60), at each parent take the children after that slot
Children are ordered by (entry distance clamped to tmin, slot), the F520 rule."""
import glob, json, struct, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trees  # noqa: E402
sys.path.insert(0, HERE)
from run import ORDER, FLAGS  # noqa: E402


def index(root):
    """node list in memory order, parent index, slot in parent, first record of every leaf slot."""
    order, par, slot, first = [root], [None], [15], []
    i = nrec = 0
    while i < len(order):
        f = {}
        for s, k in enumerate(order[i].kids):
            if k is None:
                continue
            if isinstance(k, trees.Node):
                order.append(k); par.append(i); slot.append(s)
            else:
                f[s] = nrec; nrec += len(k.labels)
        first.append(f); i += 1
    return order, par, slot


def kids_in_order(n, ray):
    h = [(trees.slab(c.box, ray), s, c) for s, c in enumerate(n.kids) if c is not None]
    return [(s, c) for hh, s, c in sorted(((x, s, c) for x, s, c in h if x is not None), key=lambda x: (x[0][0], x[1]))]


def expand(n, ray, after=16):
    k = kids_in_order(n, ray)
    if after != 16:
        slots = [s for s, _ in k]
        assert after in slots, 'cursor names a child the ray does not hit'
        k = k[slots.index(after) + 1:]
    out = []
    for _, c in k:
        out += expand(c, ray) if isinstance(c, trees.Node) else c.labels
    return out


def decode(words, ray, idx, recs, g, root_off, climb):
    order, par, slot = idx
    out, base, last = [], None, None
    kinds = []
    for lo, hi in words:
        if not (lo or hi):
            continue
        if hi & 0x10000000:
            base = ((lo << 3) - (g + 384)) & 0xffffffff
            base //= 8; kinds.append('H')
        elif hi >> 16 == 0x0050:
            o = hi & 0x7ff
            o -= 0x800 if o & 0x400 else 0
            cnt = (hi >> 11) & 0xf
            assert 0 <= base + o and base + o + cnt <= len(recs) and cnt
            out += recs[base + o: base + o + cnt]; kinds.append('i')
        elif (hi >> 16) & 0xff == 0x48:
            n = ((((lo << 7) - g - root_off) & 0xffffffff) // 128)
            cur = (hi >> 10) & 0x3f
            out += expand(order[n], ray, cur); last = n; kinds.append('N' if cur == 16 else 'C')
        else:
            raise ValueError('unknown word %08x %08x' % (lo, hi))
    ups = 0
    if climb and last is not None:
        while par[last] is not None:
            out += expand(order[par[last]], ray, slot[last]); last = par[last]; ups += 1
    return out, ''.join(kinds)


def main(raw, show):
    R, T = trees.rays(), trees.all_trees()
    tot = {'list': 0, 'climb': 0, 'climb_if_bit31': 0}
    n_ans = need = 0
    shapes, bad = {}, []
    for flag in FLAGS:
        for name in ORDER:
            j = json.load(open(sorted(glob.glob('%s/s1_%s_%s_2*.json' % (raw, flag, name)))[-1]))
            g, root_off = int(j['gas'], 16) & 0xffffffff, int(j['root_off'], 16)
            recs = trees.compile_tree(T[name])[1]
            idx = index(T[name])
            for lane, w in enumerate(j['cands'][0]['lanes']):
                A = [w[i:i + 13] for i in range(0, len(w), 13)]
                want = trees.predict(T[name], R[lane])
                got = []
                for a in A:
                    if a[0]:
                        off = ((((a[4] << 32) | a[3]) * 8) - int(j['gas'], 16) - 384) // 8
                        got += recs[off: off + (a[2] & 63)]
                    rest = want[len(got):]
                    words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]
                    n_ans += 1
                    res = {}
                    for m in tot:
                        try:
                            first = next((hi for lo, hi in words if lo or hi), 0)
                            res[m], kinds = decode(words, R[lane], idx, recs, g, root_off, m == 'climb' or (m == 'climb_if_bit31' and first >> 31 == 1))
                        except (ValueError, AssertionError, IndexError) as e:
                            res[m], kinds = 'error: %s' % e, '?'
                        tot[m] += res[m] == rest
                    shapes[kinds] = shapes.get(kinds, 0) + 1
                    need += res['list'] != rest
                    if res['climb'] != rest and len(bad) < 8:
                        bad.append((flag, name, lane, rest, res['climb'], ['%08x %08x' % x for x in words]))
    print('answers %d; remaining candidates rebuilt exactly: list only %d, list + parent climb %d, climb only when bit 31 of the first word is set %d; answers where climbing is needed %d' % (n_ans, tot['list'], tot['climb'], tot['climb_if_bit31'], need))
    print('word shapes (H header, i item, N node from the start, C node with cursor):', dict(sorted(shapes.items(), key=lambda x: -x[1])))
    for b in bad if show else bad[:3]:
        print('MISMATCH', b)


if __name__ == '__main__':
    main(sys.argv[1], '--show' in sys.argv)

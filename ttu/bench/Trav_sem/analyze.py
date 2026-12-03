"""Trav_sem: decode the logged answers and compare with the predictions. analyze.py RAWDIR [PRED.json]  (CPU only; reads raw files, writes nothing)."""
import collections, glob, json, os, re, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trees  # noqa: E402
sys.path.insert(0, HERE)   # trees puts BVH_5 (which has its own run.py) first
from run import FLAGS, ORDER  # noqa: E402

NW = 13   # R3, R32, R33, R44, R45, then pending words R56..R61, R70, R71


def answers(words):
    return [words[i:i + NW] for i in range(0, len(words), NW)]


def decode(j, tree):
    """per traversal, per lane: (candidate labels, answers)"""
    recs = trees.compile_tree(tree)[1]
    base = int(j['gas'], 16) + 384   # record table offset, checked against the dump below
    out = []
    for r in j['cands']:
        lanes = []
        for words in r['lanes']:
            seq, A = [], answers(words)
            for a in A:
                if a[0] == 0:
                    continue
                assert a[2] >> 25 == 0x50, 'unknown answer tag'
                count = a[2] & 63
                off = (((a[4] << 32) | a[3]) * 8) - base
                assert off % 8 == 0 and 0 <= off // 8 and off // 8 + count <= len(recs), 'record pointer outside our table'
                seq += recs[off // 8: off // 8 + count]
            lanes.append((seq, A))
        out.append(lanes)
    return out


def main(raw, predf):
    P = json.load(open(predf))['trees']
    T = trees.all_trees()
    R = trees.rays()
    alt = {'slot order': ('slot', True), 'ties by reverse slot': ('entry_then_revslot', True), 'unclamped entry': ('rawentry_then_slot', True),
           'exit distance': ('exit', True), 'box centre': ('centre', True), 'global best first': ('entry_then_slot', False)}
    seqs = {}
    for flag in FLAGS:
        n = ok = okset = same = trav = opt = 0
        score = collections.Counter()
        bad = []
        sessions = collections.Counter()
        for name in ORDER:
            fs = sorted(glob.glob('%s/s1_%s_%s_2*.json' % (raw, flag, name)))
            j = json.load(open(fs[-1]))
            D = decode(j, T[name])
            assert len(D) == 100
            first = [s for s, _ in D[0]]
            same += all([s for s, _ in d] == first for d in D) and all(r['lanes'] == j['cands'][0]['lanes'] for r in j['cands'])
            trav += len(D) * len(first)
            seqs[flag, name] = first
            for i, s in enumerate(first):
                p = P[name]['seq'][i]
                n += 1
                ok += s == p
                okset += sorted(s) == sorted(p)
                opt += j['islog'][i][1:] == s
                if s != p:
                    bad.append((name, i, p, s))
                for a, (key, df) in alt.items():
                    score[a] += trees.predict(T[name], R[i], key, df) == s
                A = D[0][i][1]
                sessions['sessions minus candidate answers = %d' % (len(A) - sum(a[0] != 0 for a in A))] += 1
        print('== %s: sequence = prediction %d / %d; set = slab test %d / %d; = OptiX call order %d / %d; trees identical over 100 traversals %d / %d (%d lane traversals)' %
              (flag, ok, n, okset, n, opt, n, same, len(ORDER), trav))
        print('   other models, rays matched:', ', '.join('%s %d' % (a, score[a]) for a in alt))
        print('  ', dict(sessions))
        for b in bad[:8]:
            print('   MISMATCH %s ray %d predicted %s got %s' % b)
    print('flag variants equal to none:', {f: sum(seqs[f, n] == seqs['none', n] for n in ORDER) for f in FLAGS[1:]})


def pending(raw, name, lane):
    """Print the pending entries of one traversal (flag none): node entries are shown as node numbers of our tree."""
    j = json.load(open(sorted(glob.glob('%s/s1_none_%s_2*.json' % (raw, name)))[-1]))
    g, root = int(j['gas'], 16), int(j['root_off'], 16)
    recs = trees.compile_tree(trees.all_trees()[name])[1]
    print('%s ray %d' % (name, lane))
    for a in answers(j['cands'][0]['lanes'][lane]):
        lab = recs[((((a[4] << 32) | a[3]) * 8) - g - 384) // 8] if a[0] else None
        ent = []
        for k in (5, 9):   # (R56, R57, R58, R59) = first pair of words, (R60, R61, R70, R71) = second
            for w in (a[k:k + 2], a[k + 2:k + 4]):
                if any(w):
                    off = (((w[0] << 7) & 0xffffffff) - (g & 0xffffffff)) & 0xffffffff
                    what = 'node %d' % ((off - root) // 128) if root <= off < root + 128 * 64 and (off - root) % 128 == 0 else 'other'
                    ent.append('%s hi=%05x low byte %02x dist %.4f' % (what, w[1] >> 14, w[1] & 0xff, struct.unpack('<f', struct.pack('<I', w[0] if what == 'other' else 0))[0]))
                else:
                    ent.append('-')
        print('  cand %-4s | %s' % (lab, ' | '.join(ent)))


if __name__ == '__main__':
    if sys.argv[1] == '--pending':
        pending(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', '..', 'model', 'predictions_trav_sem.json'))

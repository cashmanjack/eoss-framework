"""climb bit (bit 31 of the first node entry's hi word) against the number of waiting NODES in the exact stack when the answer is returned, hand built fan trees. Exact stack = depth first, distance order."""
import glob, json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
import trees, resume_model as RM
src = open(os.path.join(HERE, 'fan.py')).read().split("if __name__ == '__main__':")[0]
ns = {'__file__': os.path.join(HERE, 'fan.py'), '__name__': 'fan'}; exec(compile(src, 'fan.py', 'exec'), ns)
F = ns['fan_trees'](); R = trees.rays(); RAW = os.path.expanduser('~/eoss/notes/tethys/nodeentry/fan')
tab = collections.Counter(); tab_e = collections.Counter()
for name, t in F.items():
    j = json.load(open(sorted(glob.glob('%s/s1_none_%s_2*.json' % (RAW, name)))[-1])); recs = trees.compile_tree(t)[1]
    for lane, w in enumerate(j['cands'][0]['lanes']):
        ray = R[lane]; A = [w[i:i + 13] for i in range(0, len(w), 13)]
        # exact walk with stack snapshots at every leaf: list of (labels, nodes waiting, leaf items waiting)
        snaps = []; st = [('n', t)]
        while st:
            k, v = st.pop()
            if k == 'l': snaps.append((v.labels, sum(1 for kk, _ in st if kk == 'n'), sum(1 for kk, _ in st if kk == 'l'))); continue
            for _, c in reversed(RM.kids_in_order(v, ray)): st.append(('n', c) if isinstance(c, trees.Node) else ('l', c))
        # answers: one per candidate leaf slot run (a leaf with several labels = one answer?)  match answers to snapshots by candidate label
        si = 0
        for a in A:
            if not a[0]: continue
            off = ((((a[4] << 32) | a[3]) * 8) - int(j['gas'], 16) - 384) // 8
            while si < len(snaps) and snaps[si][0][0] != recs[off]: si += 1
            if si == len(snaps): break
            _, wn, wl = snaps[si]; si += 1
            first = next((a[k + 1] for k in (5, 7, 9, 11) if a[k] or a[k + 1]), 0)
            ne = sum(1 for k in (5, 7, 9, 11) if (a[k + 1] >> 16) & 0xff == 0x48)
            tab[(min(wn, 5), first >> 31)] += 1; tab_e[(ne, (first >> 24) & 0x7f if ne else -1, first >> 31)] += 1
print('waiting nodes (5 = 5 or more), climb bit:'); [print(' ', k, tab[k]) for k in sorted(tab)]
print('(node entries in the words, top byte bits 30:24, climb):', dict(sorted(tab_e.items())))

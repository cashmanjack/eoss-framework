"""F524 decode on the fan out hand trees with three readings of the cursor field (bits 15:10 of a node entry; 16 = none):
 slot    : slot id of the last child taken, in the unit's visiting order (F524): remaining = hit children after that slot in distance order
 count   : number of children taken so far: remaining = hit children, in distance order, from position `cursor` on
 mask    : 'cursor' is a threshold on slot index in SLOT order: remaining = hit children with slot > cursor, in distance order
and parent climb on/off. CPU only.   decode3.py [JSON...]   (default: the newest raw file of each fan tree)"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
import trees, resume_model as RM
import importlib.util
sp = importlib.util.spec_from_file_location('fan', os.path.join(HERE, 'fan.py')); 
RAW = os.path.expanduser('~/eoss/notes/tethys/nodeentry/fan')
src = open(os.path.join(HERE, 'fan.py')).read().split("if __name__ == '__main__':")[0]
ns = {'__file__': os.path.join(HERE, 'fan.py'), '__name__': 'fan'}; exec(compile(src, 'fan.py', 'exec'), ns)
F = ns['fan_trees'](); T0 = trees.all_trees(); R = trees.rays()

def make_expand(mode):
    def expand(n, ray, after=16):
        k = RM.kids_in_order(n, ray)
        if after != 16:
            slots = [s for s, _ in k]
            if mode == 'slot':
                assert after in slots, 'cursor names a child the ray does not hit'; k = k[slots.index(after) + 1:]
            elif mode == 'count':
                k = k[after:]
            else:
                k = [x for x in k if x[0] > after]
        out = []
        for _, c in k: out += expand(c, ray) if isinstance(c, trees.Node) else c.labels
        return out
    return expand
files = sys.argv[1:] or [sorted(glob.glob('%s/s1_none_%s_2*.json' % (RAW, n)))[-1] for n in F]
tot = {}; per = {}
for jf in files:
    name = os.path.basename(jf).split('_')[2]; t = F[name]; j = json.load(open(jf)); g, root_off = int(j['gas'], 16) & 0xffffffff, int(j['root_off'], 16)
    recs = trees.compile_tree(t)[1]; idx = RM.index(t)
    for mode in ('slot', 'count', 'mask'):
        RM.expand = make_expand(mode)
        for climb in (False, True):
            ok = n = 0
            for lane, w in enumerate(j['cands'][0]['lanes']):
                A = [w[i:i + 13] for i in range(0, len(w), 13)]; want = trees.predict(t, R[lane]); got = []
                for a in A:
                    if a[0]:
                        off = ((((a[4] << 32) | a[3]) * 8) - int(j['gas'], 16) - 384) // 8; got += recs[off: off + (a[2] & 63)]
                    rest = want[len(got):]; words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]; n += 1
                    try: r, _ = RM.decode(words, R[lane], idx, recs, g, root_off, climb)
                    except (ValueError, AssertionError, IndexError): r = None
                    ok += r == rest
            per[(name, mode, climb)] = (ok, n); a_ = tot.get((mode, climb), (0, 0)); tot[(mode, climb)] = (a_[0] + ok, a_[1] + n)
for name in F:
    print('%-5s ' % name + '  '.join('%s%s %d/%d' % (m, '+climb' if c else '', *per[(name, m, c)]) for m in ('slot', 'count', 'mask') for c in (False, True)))
print('ALL   ' + '  '.join('%s%s %d/%d' % (m, '+climb' if c else '', *tot[(m, c)]) for m in ('slot', 'count', 'mask') for c in (False, True)))

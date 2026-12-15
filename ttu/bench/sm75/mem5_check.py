"""Exactness check for counter runs whose rays need several traversal sessions (Jack, 2026-12-15).

A counter build runs ONE session per ray, so its answers can be partial and must not be compared with OptiX's final ones. The reference is, per warp of 32 rays,
a resume run of the same rays (q1_run.py) that finished with every lane equal to OptiX; its JSON 'out' is its FIRST session. The counter run's first session must
equal it in canonical form (pathproof.py, F918): OptiX places the same tree at different node offsets in each process, so every pointer the query hands back is
compared by what it points at, using each process's own tree dump (setup3 --dump-gas):
  R46:R47, R48:R49, R50:R51, R52:R53   node pointers, address >> 7: the node's slot path from the root (other high bits equal); leaf data: same offset and bytes
  R42:R43                              address >> 6 into the instance buffer: offset in that buffer (other high bits equal)
  R6:R7                                leaf data, 48 bit address: offset from the GAS and the bytes there (bits 63:48 equal)
  R2, R3, R24, R25, R40, R41, R44, R45  as they are.
A value that is not a pointer into these buffers must be equal as it is.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5'))
import gas  # noqa: E402

PLAIN = [2, 3, 24, 25, 40, 41]
PAIRS = [(6, 0), (42, 6), (44, 7), (46, 7), (48, 7), (50, 7), (52, 7)]
_h = lambda v: int(v, 16) if isinstance(v, str) else v


class Tree:
    """The tree dump of one process plus its buffer addresses (from that run's JSON)."""
    def __init__(self, j, gas_path):
        self.d = open(gas_path, 'rb').read(); self.base = _h(j['gas'])
        self.ias, self.ias_size = _h(j['ias_addr']), j['ias_size']
        self.path = {o: v['path'] for o, v in gas.walk(self.d).items()}

    def canon_pair(self, o, lo, sh):
        a, b = o[lo], o[lo + 1]
        if sh == 0: addr, rest = a | ((b & 0xffff) << 32), b >> 16
        else: addr, rest = (((b & 0x1ff) << 32) | a) << sh, b & ~0x1ff
        off = addr - self.base
        if 0 <= off < len(self.d):
            st = off - off % 128
            if st in self.path: return ('node', self.path[st], off - st, rest)
            return ('data', off, self.d[off:off + 64].hex(), rest)
        if 0 <= addr - self.ias < self.ias_size: return ('ias', addr - self.ias, rest)
        return ('raw', a, b)

    def canon(self, o):
        """One lane's registers in canonical form: [(name, value)]."""
        return [('R%d' % r, o[r]) for r in PLAIN] + [('R%d:R%d' % (lo, lo + 1), self.canon_pair(o, lo, sh)) for lo, sh in PAIRS]


def diff(x, y):
    return [n for (n, a), (_, b) in zip(x, y) if a != b]


def compare(j, tree, refs):
    """j, tree: the counter run's json and Tree; refs: list (per warp) of (resume run json, its Tree). Returns (lanes compared, [(warp, lane, reason)])."""
    bad = []; n = 0
    r, rt = refs[0]
    for lane, o in enumerate(j['out']):   # the running block's first warp, every lane
        n += 1
        if j['ref'][lane] != r['ref'][lane]: bad.append((0, lane, 'different ray (OptiX answers differ)'))
        d = diff(tree.canon(o), rt.canon(r['out'][lane]))
        if d: bad.append((0, lane, 'registers %s' % d))
    if j['warps'] > 1:   # lane 0 of every warp of every block that ran (every block traces the same rays)
        w16 = j['warps']
        if len(j['warp_out']) % w16 or not j['warp_out'] or len(refs) != w16: bad.append((-1, -1, 'warp_out %d, refs %d, warps %d' % (len(j['warp_out']), len(refs), w16)))
        else:
            for k, o in enumerate(j['warp_out']):
                w = k % w16; n += 1
                d = diff(tree.canon(o), refs[w][1].canon(refs[w][0]['out'][0]))
                if d: bad.append((w, 0, 'block %d registers %s' % (k // w16, d)))
    return n, bad

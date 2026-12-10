"""F728 tables from the raw files in /dev/shm/f727/pf: exact residency over EVERY sector of the BVH (set of sectors L2 resident in more than half the launches, and the highest residency of any other sector), and chain cycles per level."""
import glob, json, struct, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import residency, walk, RAW  # noqa: E402

print('(b) grid:2500 triangles, 1 warp, L2 flushed, 20 launches')
for line in open(sorted(glob.glob(RAW + '/tri_*.jsonl'))[-1]):
    r = json.loads(line); d = open(r['gas'], 'rb').read(); res, ctl = residency(r['probe']); nodes, blocks, bare = walk(d, *r['xy'])
    exp = set()
    if r['stage']:
        for o in list(nodes) + list(blocks): exp |= set(range(o // 32, o // 32 + 4))
    got = set(np.nonzero(res > 0.5)[0].tolist()); other = [res[i] for i in range(len(res)) if i not in exp]
    print(' %s s%d hit %d: sectors resident %d, expected from the CPU walk %d, missing %d, extra %d | highest residency of any other sector %.2f, lowest of an expected one %s | %.0f cycles | %d sectors in BVH' % (
        r['ray'], r['stage'], r['hit'], len(got), len(exp), len(exp - got), len(got - exp), max(other), '%.2f' % min(res[i] for i in exp) if exp else '-', r['cycles_med'], len(res)))
print('(a) chain, custom primitive GAS, 1 warp, L2 flushed, 2 processes x 20 launches')
rows = [json.loads(l) for l in open(sorted(glob.glob(RAW + '/chain_*.jsonl'))[-1])]
worst = 0.0
for r in rows:
    res, _ = residency(r['probe']); d = open(r['gas'], 'rb').read(); root = struct.unpack_from('<Q', d, 0x20)[0]
    exp = set()
    if r['stage']:
        for i in range(r['D']): o = root + 128 * i * r['stride_nodes']; exp |= set(range(o // 32, o // 32 + 4))
    got = set(np.nonzero(res > 0.5)[0].tolist()); worst = max(worst, max(res[i] for i in range(len(res)) if i not in exp))
    r['extra'], r['missing'] = len(got - exp), len(exp - got)
print(' extra resident sectors over all %d chain runs: %d, missing: %d, highest residency of any other sector %.2f' % (len(rows), sum(r['extra'] for r in rows), sum(r['missing'] for r in rows), worst))
slope = {}
for st in (1, 32):
    for v in ('miss', 'hit'):
        c = {D: float(np.median([x for r in rows if r['D'] == D and r['stride_nodes'] == st and r['variant'] == v and r['stage'] == 1 for x in r['cycles']])) for D in (4, 8, 12)}
        print(' child %4d B after parent, %-4s ray: D4 %.0f, D8 %.0f, D12 %.0f cycles, %.0f cycles per level' % (128 * st, v, c[4], c[8], c[12], (c[12] - c[4]) / 8))

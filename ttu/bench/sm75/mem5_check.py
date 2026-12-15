"""Exactness check for counter runs whose rays need several traversal sessions (Jack, 2026-12-15).

A counter build runs ONE session per ray, so its answers can be partial and must not be compared with OptiX's final ones. The reference is, per warp of 32 rays,
a resume run of the same rays (q1_run.py) that finished with every lane equal to OptiX; its JSON 'out' is its FIRST session. The counter run's first session must
equal it, register for register (variant_run.sig: hit, t, u, v, primitive, flags, pending words; addresses relative to that process's GAS).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'config'))
from variant_run import sig, REGS  # noqa: E402


def compare(j, refs):
    """j: counter run json; refs: list (per warp) of resume run jsons. Returns (lanes compared, [(warp, lane, reason)])."""
    bad = []; n = 0
    mine = sig(j)
    for lane, a in enumerate(mine):   # the running block's first warp, every lane
        r = refs[0]; n += 1
        if j['ref'][lane] != r['ref'][lane]: bad.append((0, lane, 'different ray (OptiX answers differ)'))
        d = [REGS[k] for k, (x, y) in enumerate(zip(a, sig(r)[lane])) if x != y]
        if d: bad.append((0, lane, 'registers %s' % d))
    if j['warps'] > 1:   # lane 0 of every other warp of the running block
        wo = sig({'gas': j['gas'], 'out': j['warp_out']})
        if len(wo) != j['warps'] or len(refs) != j['warps']: bad.append((-1, -1, 'warp_out %d, refs %d, warps %d' % (len(wo), len(refs), j['warps'])))
        else:
            for w in range(j['warps']):
                n += 1
                d = [REGS[k] for k, (x, y) in enumerate(zip(wo[w], sig(refs[w])[0])) if x != y]
                if d: bad.append((w, 0, 'registers %s' % d))
    return n, bad

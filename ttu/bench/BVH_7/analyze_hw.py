"""Compare the stage 1 results of run.py (notes/bvh7/*.json, newest per label) with the CPU predictions (/dev/shm/bvh7hw/pred.json). Prints counts and every mismatch."""
import glob, json, os, struct, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
fl = lambda u: struct.unpack('<f', struct.pack('<I', u))[0]
pred = json.load(open('/dev/shm/bvh7hw/pred.json'))
def newest(label):
    fs = sorted(glob.glob('%s/notes/bvh7/%s_2*.json' % (ROOT, label))); return fs[-1] if fs else None
def lanes(j):
    out = []
    for o in j['out']:
        if o[45] == 0xffffffff and o[44] == 0xffffffff and o[32] == 0xffffffff and o[33] == 0xffffffff: out.append(None)
        else: out.append(dict(t=fl(o[45] & 0x7fffffff), u=fl(o[32] & 0x7fffffff), v=fl(o[33]), flags=o[44], back=o[32] >> 31, sign_t=o[45] >> 31))
    return out
for label, key in (('ctl_set', 'base'), ('e1_set', 'e1_anchor_x'), ('e2_set', 'e2_b_x'), ('e3_set', 'e3_anchor_z_prefix')):
    f = newest(label); j = json.load(open(f)); L = lanes(j); P = pred[key]; bad = []; maxdu = 0; maxdt = 0
    for i in range(32):
        want = P['hit'][i]; got = L[i] is not None
        if want != got: bad.append((i, 'hit/miss', want, got)); continue
        if got:
            t = P['t'][i]; u, v = P['uv'][i]
            dt = abs(L[i]['t'] - t) / t; du = max(abs(L[i]['u'] - u), abs(L[i]['v'] - v)); maxdt = max(maxdt, dt); maxdu = max(maxdu, du)
            if dt > 1e-5 or du > 1e-5: bad.append((i, 't/u/v', (t, u, v), (L[i]['t'], L[i]['u'], L[i]['v'])))
    ref = j['ref']; refhit = [r['hit'] for r in ref]
    print('%-8s %-20s hits predicted %2d got %2d | lanes mismatching the prediction: %d | max rel dt %.2e max abs d(u,v) %.2e | OptiX reference hits (unedited tree) %d' % (label, key, sum(P['hit']), sum(x is not None for x in L), len(bad), maxdt, maxdu, sum(refhit)))
    for b in bad[:6]: print('    ', b)
    if label == 'e3_set': print('    e3 t values on hit lanes:', sorted({round(x['t'], 4) for x in L if x}), 'flags', sorted({hex(x['flags']) for x in L if x}))
for label in ('ctl_miss', 'e1_miss', 'e2_miss', 'e3_miss', 'e1_hit', 'e2_hit', 'e3_hit'):
    j = json.load(open(newest(label))); L = lanes(j)
    print('%-9s all 32 lanes %s' % (label, 'miss (all ones)' if all(x is None for x in L) else 'hit t=%s' % sorted({round(x['t'], 4) for x in L if x})))

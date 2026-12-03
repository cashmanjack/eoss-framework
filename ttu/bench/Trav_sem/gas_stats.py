"""Offline checks and statistics of saved OptiX SM89 GAS dumps (no GPU). Rules tested per internal node:
  parent  : i32 at +0x18 = (parent offset - node offset) / 128 (root: 0)
  slot    : bits 28..31 of the word at +0x14 = this node's slot in its parent (root: 15)
  records : custom primitive GAS only: (low 44 bits of the u64 at +0x10) * 8 - GAS address = address of the node's first 8 byte
            primitive record; a leaf slot covers (type & 0x3f) records, consecutive in slot order
Usage: gas_stats.py FILE...   (prints one summary per kind: triangle / custom)"""
import collections, struct, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'BVH_5'))
import gas  # noqa: E402

tot = collections.defaultdict(collections.Counter)
for f in sys.argv[1:]:
    d = open(f, 'rb').read()
    try:
        W = gas.walk(d)
    except Exception as e:
        print('skip', f, type(e).__name__); continue
    me, rectab = struct.unpack_from('<Q', d, 0xd0)[0], struct.unpack_from('<I', d, 0xa0)[0]
    nprim = struct.unpack_from("<I", d, 0x74)[0]
    custom = rectab != 0
    c = tot['custom' if custom else 'triangle']
    c['files'] += 1
    ranges = []
    for off, n in W.items():
        c['nodes'] += 1
        S = list(gas.slots(d, off))
        c['children_%02d' % len(S)] += 1
        if [s[0] for s in S] != list(range(len(S))): c['nodes_with_gap_in_slots'] += 1
        kinds = ''.join('n' if s[1] == 'node' else 'l' for s in S)
        c['mixed_node_leaf' if 'n' in kinds and 'l' in kinds else 'only_' + (kinds[:1] or 'none')] += 1
        par = struct.unpack_from('<i', d, off + 0x18)[0]
        want = 0 if n['parent'] is None else (n['parent'] - off) // 128
        c['parent_ok' if par == want else 'parent_bad'] += 1
        sl = struct.unpack_from('<I', d, off + 0x14)[0] >> 28
        c['slot_ok' if sl == (15 if n['parent'] is None else n['path'][-1]) else 'slot_bad'] += 1
        # slot order against box centres: share of consecutive slot pairs that do not decrease, per axis
        cen = [[(s[3][a][0] + s[3][a][1]) / 2 for a in range(3)] for s in S]
        for a in range(3):
            for p, q in zip(cen, cen[1:]):
                c['pairs_%s' % 'xyz'[a]] += 1; c['nondecr_%s' % 'xyz'[a]] += q[a] >= p[a]
        leaves = [s for s in S if s[1] == 'leaf']
        for s in leaves:
            c['leaftype_%02x' % s[2]] += 1
        if custom and leaves:
            k = (struct.unpack_from('<Q', d, off + 0x10)[0] & ((1 << 44) - 1)) * 8 - me - rectab
            if k % 8 or not 0 <= k // 8 < nprim: c['recbase_bad'] += 1; continue
            k //= 8
            for s in leaves:
                m = s[2] & 0x3f; ranges.append((k, k + m)); k += m
    if custom:
        ranges.sort()
        ok = ranges and ranges[0][0] == 0 and ranges[-1][1] == nprim and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
        c['files_records_partition' if ok else 'files_records_NOT_partition'] += 1
        prim = sorted(struct.unpack_from('<I', d, rectab + 8 * i)[0] for i in range(nprim))
        c['files_records_permutation' if prim == list(range(nprim)) else 'files_records_NOT_permutation'] += 1
for kind, c in tot.items():
    print('== %s' % kind)
    for k in sorted(c):
        print('  %-32s %d' % (k, c[k]))

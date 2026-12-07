"""Occ_1: summarize run_ox.py output + exact per ray comparison of default against fast (same process index). usage: ox_sum.py SUMMARY.json"""
import json, sys, statistics as st, struct, collections
J = json.load(open(sys.argv[1])); RAW = '/dev/shm/occ1/oxraw/'
cell = collections.defaultdict(lambda: collections.defaultdict(list)); first = {}
for j in J: cell[(j['input'], j['kind'])][j['build']].append(j['ms_median']); first.setdefault((j['input'], j['kind'], j['build'], j['proc']), j)
for (inp, kind), b in cell.items():
    d, f = st.median(b['default']), st.median(b['fast']); j = first[(inp, kind, 'default', 0)]; g = first[(inp, kind, 'fast', 0)]
    print('%-9s %-7s n %8d | default %.4f ms (procs %s) fast %.4f ms (%s) | fast/default %.3f | hits %d vs %d | cand %d vs %d | GAS bytes %d vs %d' % (inp, kind, j['n'], d, ['%.4f' % x for x in b['default']], f, ['%.4f' % x for x in b['fast']], f / d, j['hits'], g['hits'], j['candidates'], g['candidates'], j['gas_bytes'], g['gas_bytes']))
print('exact per ray comparison (default vs fast, process 0):')
for inp, kind in cell:
    a = open(RAW + first[(inp, kind, 'default', 0)]['rawtag'] + '_' + kind + '.bin', 'rb').read(); b = open(RAW + first[(inp, kind, 'fast', 0)]['rawtag'] + '_' + kind + '.bin', 'rb').read(); n = len(a) // 8
    A = struct.unpack('<%dI' % (2 * n), a); B = struct.unpack('<%dI' % (2 * n), b)
    if kind in ('pts', 'ptsx'): print(' %-9s %-7s queries with equal count: %d of %d' % (inp, kind, sum(A[2 * i] == B[2 * i] for i in range(n)), n)); continue
    same_t = sum(A[2 * i] == B[2 * i] for i in range(n)); same_p = sum(A[2 * i] == B[2 * i] and A[2 * i + 1] == B[2 * i + 1] for i in range(n)); hitrays = sum(A[2 * i] != 0xffffffff for i in range(n))
    print(' %-9s %-7s rays with identical t (bits, miss included): %d of %d (hit rays %d); identical t and primitive: %d' % (inp, kind, same_t, n, hitrays, same_p))

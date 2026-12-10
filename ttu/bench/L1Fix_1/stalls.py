"""stalls.py TAG...: from /dev/shm/l1fix/raw/src_TAG.csv (ncu --page source --print-source sass --csv) sum the stall samples by place in the kernel, as shares of all samples. Prints no instruction listing.
A wait is a NOP that waits on scoreboards; the places are told apart by what was issued just before. Also the instruction count and the ncu duration from ncu_TAG_*.csv."""
import csv, glob, sys
D = '/dev/shm/l1fix/raw'
for tag in sys.argv[1:]:
    rows = list(csv.reader(open('%s/src_%s.csv' % (D, tag)))); h = rows[1]; L = [dict(zip(h, r)) for r in rows[2:] if len(r) == len(h)]
    n = lambda d, k: int(d[k].replace(',', '')) if d[k] not in ('', '-') else 0
    src = [d['Source'].strip() for d in L]
    isetp = [i for i, s in enumerate(src) if s.startswith('ISETP.NE.AND P0')][0]
    group = isetp + 2
    after = [i for i in range(group, len(src)) if src[i].startswith('ISETP.NE.AND P1')][0] - 1   # the wait behind the group
    idxw = [i for i in range(isetp) if src[i].startswith('IADD3 R1, R92')]; idxw = idxw[0] - 1 if idxw else None
    place = {'index wait': [idxw] if idxw is not None else [], 'ray record wait (before the group)': [isetp - 1], 'entry to the traversal unit': list(range(group, group + 2)), 'wait for traversal results': [after]}
    tot = sum(n(d, '# Samples') for d in L)
    out = ['%s %.1f%%' % (k, 100 * sum(n(L[i], '# Samples') for i in v) / tot) for k, v in place.items()]
    used = {i for v in place.values() for i in v}
    out.append('all else %.1f%%' % (100 * sum(n(d, '# Samples') for i, d in enumerate(L) if i not in used) / tot))
    f = sorted(glob.glob('%s/ncu_%s_*.csv' % (D, tag)))[-1]; r = [x for x in csv.reader(open(f)) if x and not x[0].startswith('==')]; m = dict(zip(r[0], r[-1]))
    print(tag, '| samples %d | duration %s ns |' % (tot, m.get('gpu__time_duration.sum')), ' | '.join(out))

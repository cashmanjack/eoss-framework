"""Old next to new tables from model/conc3_analyze.py outputs (text files): tables.py OLD.txt NEW.txt  -> markdown rows: arm | random sib old/new | random hi old/new | coherent sib old/new | coherent hi old/new (matched ratios)."""
import re, sys
def parse(f):
    d, sc = {}, None
    for l in open(f):
        m = re.match(r'scene (\S+): alone n (\d+), rate median ([\d.]+)', l)
        if m: sc = m.group(1); d[(sc, '_alone')] = float(m.group(3)); continue
        m = re.match(r'\s+(\S+)\s+paired ([\d.]+) pooled ([\d.]+) matched ([\d.]+)', l)
        if m and sc: d[(sc, m.group(1))] = (float(m.group(4)), float(m.group(3)))
    return d
o, n = parse(sys.argv[1]), parse(sys.argv[2])
print('alone rays/us (32 SMs): random old %.0f new %.0f | coherent old %.0f new %.0f' % (o[('soup100000', '_alone')], n[('soup100000', '_alone')], o[('tri1', '_alone')], n[('tri1', '_alone')]))
def g(d, sc, k): return '%.3f' % d[(sc, k)][0] if (sc, k) in d else '-'
names = sorted({k[1] for k in o if k[1] != '_alone'} | {k[1] for k in n if k[1] != '_alone'}, key=lambda s: (s.replace('hi_', 'x_'), s))
sibs = [k for k in names if k.startswith('sib_')]
print('| stream (sib / hi) | random sib old | random sib new | random hi old | random hi new | coherent sib old | coherent sib new | coherent hi old | coherent hi new |'); print('|---|---|---|---|---|---|---|---|---|')
for s in sibs:
    h = 'hi_' + s[4:]
    if not any(k[1] == h for k in list(o) + list(n)): h = 'hi_' + s[4:].replace('4', '2', 1)   # sib 4 blocks per SM pairs with hi 2 per SM (same 128 blocks)
    row = [s[4:]]
    for sc, k in (('soup100000', s), ('soup100000', h), ('tri1', s), ('tri1', h)): row += [g(o, sc, k), g(n, sc, k)]
    print('| ' + ' | '.join(row) + ' |')

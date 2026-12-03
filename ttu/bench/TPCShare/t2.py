"""T2: sibling pair against other TPC pair, small BVH (par:256:s, about 17 KB), identical rays, 1 and 20 warps per SM. Own encoder group."""
import json, os, sys
from common import *

T8 = ['--clock', '--sync', '--smfilter', '--gtime', '--regs', '96', '--max-out', '93']
PAIRS = ['0,0', '2,2', '1,1', '0,1', '0,2', '2,3', '2,4']
SCENE = 'par:256:s'


def per_sm(j):
    out = {}
    for l in j['launches'][1:]:
        for b in l['per_block']:
            c = b['warp_clk']; g = b['gt']
            out.setdefault(b['sm'], []).append(dict(span=max(e for _, e in c) - min(s for s, _ in c), lat=med([e - s for s, e in c]), g0=min(s for s, _ in g), g1=max(e for _, e in g), res=b['res']))
    return out


def summarize(j, warps):
    p = per_sm(j); r = {}
    for sm, v in p.items(): r[sm] = dict(span=med([x['span'] for x in v]), lat=med([x['lat'] for x in v]))
    if len(p) == 2:
        a, b = p.values()
        r['overlap'] = med([max(0, min(x['g1'], y['g1']) - max(x['g0'], y['g0'])) / max(x['g1'] - x['g0'], y['g1'] - y['g0']) for x, y in zip(a, b)])
    results = {tuple(w) for v in p.values() for x in v for w in x['res']}
    r['distinct_results'] = sorted(results)
    return r


def main():
    base0, base1 = build('base', 0, BASE_FLAGS), build('base', 1, BASE_FLAGS)
    t0, t1 = build('t8', 0, T8), build('t8', 1, T8)
    go(base0, 't2_s0base', ['--warps', '1', '--repeat', '2'])
    go(t0, 't2_s0', ['--scene', SCENE, '--warps', '20', '--blocks', str(NSM), '--repeat', '2', '--sms', '0,1'], blocks_ran=2)
    go(base1, 't2_first_base', ['--warps', '1', '--repeat', '1'])
    chk = hit_miss_check(base1, t1, 't2')
    rows = []
    for warps in (1, 20):
        for rep in range(3):
            for p in PAIRS:
                j = go(t1, 't2_w%d_%s_r%d' % (warps, p.replace(',', '-'), rep), ['--scene', SCENE, '--warps', str(warps), '--blocks', str(NSM), '--repeat', '6', '--sms', p], blocks_ran=1 if p.split(',')[0] == p.split(',')[1] else 2)
                s = summarize(j, warps); rows.append(dict(warps=warps, pair=p, rep=rep, summary={str(k): v for k, v in s.items()}))
                assert len(s['distinct_results']) == 1 and s['distinct_results'][0][0] & 1 == 0, 'STOP wrong result %s' % (s['distinct_results'],)
    json.dump(dict(checks=chk, rows=rows), open(os.path.join(RAW, 't2_summary_%s.json' % stamp()), 'x'), indent=1)
    for warps in (1, 20):
        def sp(p, sm): return med([r['summary'][str(sm)]['span'] for r in rows if r['warps'] == warps and r['pair'] == p])
        solo = {0: sp('0,0', 0), 2: sp('2,2', 2), 1: sp('1,1', 1)}
        print('warps', warps, 'alone span cycles', solo)
        for p in ('0,1', '0,2', '2,3', '2,4'):
            a, b = map(int, p.split(','))
            sa, sb = sp(p, a), sp(p, b)
            ov = med([r['summary']['overlap'] for r in rows if r['warps'] == warps and r['pair'] == p])
            print('  pair %s: SM%d %d (%.2fx alone) SM%d %d (%s) aggregate rate %s of one SM, overlap %.2f' % (p, a, sa, sa / solo[a], b, sb, '%.2fx' % (sb / solo[b]) if b in solo else '-', '%.2f' % (solo[a] / sa + solo.get(b, solo[a]) / sb), ov))


if __name__ == '__main__': main()

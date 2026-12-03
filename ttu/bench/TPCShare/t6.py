"""T6: same GPC against different GPC pairs. Own encoder group."""
import json, os
from common import *
from t3 import T8, M5, res_ok, blocks

PAIRS = {'same': ['0,24', '2,26'], 'diff': ['0,2', '0,4']}


def span(j, sm):
    return med([max(e for _, e in p[sm]['warp_clk']) - min(s for s, _ in p[sm]['warp_clk']) for p in blocks(j)])


def main():
    base1 = build('base', 1, BASE_FLAGS)
    t0, t1 = build('t8', 0, T8), build('t8', 1, T8)
    m0, m1 = build('m5', 0, M5), build('m5', 1, M5)
    go(t0, 't6_s0', ['--warps', '1', '--blocks', str(NSM), '--repeat', '2', '--sms', '0,24'], blocks_ran=2)
    go(m0, 't6_s0m', ['--warps', '1', '--blocks', str(NSM), '--repeat', '2', '--sms', '24,0'], blocks_ran=2)
    chk = [hit_miss_check(base1, t1, 't6_t8'), hit_miss_check(base1, m1, 't6_m5')]
    rows = []
    for rep in range(3):
        for tag, scene, w in (('a', 'par:256:s', 20), ('b', 'par:16384:s', 4)):
            solo = {}
            for sm in (0, 2, 4, 24, 26):
                j = go(t1, 't6%s_alone%d_r%d' % (tag, sm, rep), ['--scene', scene, '--warps', str(w), '--blocks', str(NSM), '--repeat', '6', '--sms', '%d,%d' % (sm, sm)], blocks_ran=1); res_ok(j, 0); solo[sm] = span(j, sm)
            for kind, ps in PAIRS.items():
                for p in ps:
                    a, b = map(int, p.split(','))
                    j = go(t1, 't6%s_%s_r%d' % (tag, p.replace(',', '-'), rep), ['--scene', scene, '--warps', str(w), '--blocks', str(NSM), '--repeat', '6', '--sms', p], blocks_ran=2); res_ok(j, 0)
                    rows.append(dict(m=tag, kind=kind, pair=p, rep=rep, v=(span(j, a) / solo[a] + span(j, b) / solo[b]) / 2))
        cold = {}
        for kind, ps in (('alone', ['0,0']), ('same', ['24,0']), ('diff', ['2,0'])):
            for p in ps:
                j = go(m1, 't6c_%s_r%d' % (p.replace(',', '-'), rep), ['--scene', 'par:1024:s', '--warps', '1', '--blocks', str(NSM), '--repeat', '11', '--sms', p], blocks_ran=1 if kind == 'alone' else 2); res_ok(j, 0)
                cy = med([x[0]['warp_clk'][0][1] - x[0]['warp_clk'][0][0] for x in blocks(j)])
                if kind == 'alone': cold[rep] = cy
                else: rows.append(dict(m='c', kind=kind, pair=p, rep=rep, v=1 - cy / cold[rep]))
    json.dump(dict(checks=chk, rows=rows), open(os.path.join(RAW, 't6_summary_%s.json' % stamp()), 'x'))
    for m in 'abc':
        for kind in ('same', 'diff'):
            v = [r['v'] for r in rows if r['m'] == m and r['kind'] == kind]
            print('T6 (%s) %s GPC: median %.3f range %.3f to %.3f' % (m, kind, med(v), min(v), max(v)))


if __name__ == '__main__': main()

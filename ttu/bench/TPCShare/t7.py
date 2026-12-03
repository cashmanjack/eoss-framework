"""T7: box heavy against triangle heavy work on the two SMs. Own encoder group."""
import json, os, sys
from common import *
from t3 import T8, res_ok, blocks

RING = ['ring:1024', 'ring:2048', 'ring:4096']
PAR = ['par:128:s', 'par:256:s', 'par:512:s']
W = 20


def go1(t1, tag, scene, sms, scene2=None, rep=6):
    nb = 1 if sms.split(',')[0] == sms.split(',')[1] else 2
    j = go(t1, tag, ['--scene', scene, '--warps', str(W), '--blocks', str(NSM), '--repeat', str(rep), '--sms', sms] + (['--scene2', scene2] if scene2 else []), blocks_ran=nb)
    res_ok(j, 0)
    if j['ref'][0]['hit'] or (scene2 and j['ref2']['hit']): sys.exit('STOP OptiX says hit %s' % j['_file'])
    return j


def spans(j):
    out, ov = {}, []
    for p in blocks(j):
        for sm, b in p.items(): out.setdefault(sm, []).append(max(e for _, e in b['warp_clk']) - min(s for s, _ in b['warp_clk']))
        if len(p) == 2:
            g = [(min(s for s, _ in b['gt']), max(e for _, e in b['gt'])) for b in p.values()]
            ov.append(max(0, min(g[0][1], g[1][1]) - max(g[0][0], g[1][0])) / max(g[0][1] - g[0][0], g[1][1] - g[1][0]))
    return {k: med(v) for k, v in out.items()}, (med(ov) if ov else None)


def main():
    base1 = build('base', 1, BASE_FLAGS)
    t0, t1 = build('t8', 0, T8), build('t8', 1, T8)
    go(t0, 't7_s0', ['--scene', 'ring:1024', '--scene2', 'par:128:s', '--warps', str(W), '--blocks', str(NSM), '--repeat', '2', '--sms', '0,1'], blocks_ran=2)
    chk = hit_miss_check(base1, t1, 't7')
    for sc in RING[:1] + PAR[:1]:   # smallest first: one warp, new scene
        j = go(t1, 't7_first_' + sc.replace(':', ''), ['--scene', sc, '--warps', '1', '--blocks', str(NSM), '--repeat', '1', '--sms', '0,0'], blocks_ran=1); res_ok(j, 0)
    solo = {}
    for sc in RING + PAR:
        solo[sc] = spans(go1(t1, 't7_cal_' + sc.replace(':', ''), sc, '0,0'))[0][0]
        print('calibration', sc, solo[sc], flush=True)
    pairs = sorted(((abs(__import__('math').log(solo[b] / solo[t])), b, t) for b in RING for t in PAR))
    chosen = [pairs[0][1:]]
    chosen.append(next((b, t) for _, b, t in pairs[1:] if (b, t) != chosen[0]))
    print('chosen pairs', chosen, flush=True)
    rows = []
    for pi, (B_, T_) in enumerate(chosen):
        for rep in range(3):
            s = {k: spans(go1(t1, 't7_p%d_solo%s_r%d' % (pi, k, rep), sc, '0,0'))[0][0] for k, sc in (('B', B_), ('T', T_))}
            for where, sms in (('sib', '0,1'), ('other', '0,2')):
                a, b = map(int, sms.split(','))
                for arm, s1, s2 in (('BB', B_, None), ('TT', T_, None), ('BT', B_, T_), ('TB', T_, B_)):
                    sp, ov = spans(go1(t1, 't7_p%d_%s_%s_r%d' % (pi, where, arm, rep), s1, sms, s2))
                    agg = s[arm[0]] / sp[a] + s[arm[1]] / sp[b]
                    rows.append(dict(pair=pi, B=B_, T=T_, rep=rep, where=where, arm=arm, agg=agg, overlap=ov, ratio_a=sp[a] / s[arm[0]], ratio_b=sp[b] / s[arm[1]], solo=s))
    json.dump(dict(checks=chk, solo=solo, chosen=chosen, rows=rows), open(os.path.join(RAW, 't7_summary_%s.json' % stamp()), 'x'))
    for pi, (B_, T_) in enumerate(chosen):
        r0 = [r for r in rows if r['pair'] == pi]
        print('pair %d: B %s T %s, solo span B %d T %d' % (pi, B_, T_, med([r['solo']['B'] for r in r0]), med([r['solo']['T'] for r in r0])))
        for where in ('sib', 'other'):
            for arm in ('BB', 'TT', 'BT', 'TB'):
                r = [x for x in r0 if (x['where'], x['arm']) == (where, arm)]
                print('  %-5s %s aggregate %.3f (range %.3f to %.3f), slowdowns %.2f %.2f, overlap %.2f' % (where, arm, med([x['agg'] for x in r]), min(x['agg'] for x in r), max(x['agg'] for x in r), med([x['ratio_a'] for x in r]), med([x['ratio_b'] for x in r]), med([x['overlap'] for x in r])))


if __name__ == '__main__': main()

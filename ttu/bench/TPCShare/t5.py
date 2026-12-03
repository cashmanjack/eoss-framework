"""T5 (Jack's approval 2026-12-02, TTUCCTL rate test only): a persistent plain victim on SM 0 while one warp on SM 1 (sibling) or SM 2 (control) repeats TTUCCTL.IVALL with no TTU session.
    t5.py                stage 0 of every pair, then the single TTUCCTL, then the rates; any fault, hang or wrong value stops."""
import json, os
from common import *

PAIRS = [('single', 1, 0), ('p100us', 50, 100000), ('p10us', 500, 10000), ('p1us', 5000, 1000), ('b2b', 150000, 0)]
VICTIMS = {'lat': 0, 'l1': 1}


def flags(N, ns): return ['--smfilter', '--clock', '--gtime', '--regs', '104', '--max-out', '93', '--cctlloop', str(N), '--cctlns', str(ns)]


def run(binp, tag, sm, victim, repeat):
    # 141 blocks, not 142: with the victim on SM 0 the 142nd block wrapped onto SM 2 (two warps there, found in stage 0); at most one block per SM this way
    j = go(binp, tag, ['--warps', '1', '--blocks', str(NSM - 1), '--repeat', str(repeat), '--sms', '%d,%d' % (sm, sm)] + (['--victim', '0:%d' % victim] if victim is not None else []), blocks_ran=1)
    for l in j['launches']:
        for b in l['per_block']:
            if b['sm'] != sm: sys.exit('STOP wrong SM %s' % j['_file'])
    for lane in j['out']:
        if lane[88] != 0 or lane[20] != sm: sys.exit('STOP loop counter %d or SM %d wrong %s' % (lane[88], lane[20], j['_file']))
        if [lane[k] for k in (12, 13, 14, 15, 16, 17)] != [j['out'][0][k] for k in (12, 13, 14, 15, 16, 17)]: sys.exit('STOP input registers differ %s' % j['_file'])
    return j


def analyze(j):
    v = json.load(open(j['_file'] + '.victim'))
    if v['sm'] != 0: sys.exit('STOP victim on SM %d' % v['sm'])
    win = [tuple(b['gt'][0]) for l in j['launches'] for b in l['per_block']]
    S = v['samples']
    alone = [s for s in S if s[1] < win[0][0] - 100000]
    inside = [s for s in S if any(a <= s[0] and s[1] <= b for a, b in win)]
    overlap = [s for s in S if any(s[0] < b + 1000 and s[1] > a - 1000 for a, b in win)]
    f = lambda L: dict(n=len(L), clk=sum(s[2] for s in L) / len(L), hit=sum(s[3] for s in L) / sum(s[4] for s in L)) if L else None
    return f(alone), f(inside), f(overlap), med([b - a for a, b in win])


def health(sess, ref, tag):
    for scene, want in (('tri1', 1), ('par:1024:s', 0)):
        j = go(sess, tag + '_health', ['--scene', scene, '--warps', '1', '--repeat', '3'], blocks_ran=1)
        got = [j['out'][0][k] for k in (3, 44, 45)]
        if (got[0] & 1) != want or (scene in ref and got != ref[scene]): sys.exit('STOP session health check failed %s %s' % (scene, got))
        ref.setdefault(scene, got)


def main():
    sess = build('base', 1, BASE_FLAGS)
    s0 = {n: build('c_' + n, 0, flags(N, ns)) for n, N, ns in PAIRS}
    ref, rows = {}, []
    health(sess, ref, 't5_first')

    def arm(stage, name, N, ns, binp, reps):
        for sm in (1, 2):
            for vn, vt in VICTIMS.items():
                for rep in range(reps):
                    j = run(binp, 't5_s%d_%s_%s_sm%d_r%d' % (stage, name, vn, sm, rep), sm, vt, 3 if N == 1 else 30)
                    a, i, o, w = analyze(j)
                    use = o if N == 1 else i
                    r = dict(stage=stage, rate=name, N=N, ns=ns, sm=sm, victim=vn, rep=rep, alone=a, inside=i, overlap=o, window_ns=w, period_ns=w / N)
                    rows.append(r)
                    print('stage %d %-6s SM%d %-3s rep %d: period %.0f ns, chunk ratio %s, hit %.4f -> %s (n %d/%d)' % (stage, name, sm, vn, rep, w / N, 'n/a' if N == 1 or not i else '%.4f' % (i['clk'] / a['clk']), a['hit'],
                          '%.4f' % use['hit'] if use else 'n/a', a['n'], use['n'] if use else 0), flush=True)

    for name, N, ns in PAIRS:   # stage 0: no TTU instruction
        run(s0[name], 't5_s0first_' + name, 1, None, 1)
        arm(0, name, N, ns, s0[name], 1)
    print('stage 0 done, no fault', flush=True)
    s1 = {n: build('c_' + n, 1, flags(N, ns)) for n, N, ns in PAIRS}
    for name, N, ns in PAIRS:
        for sm in (1, 2):   # smallest first: one launch, no victim
            run(s1[name], 't5_s1first_%s_sm%d' % (name, sm), sm, None, 1)
        health(sess, ref, 't5_after_first_' + name)
        print('stage 1 %s: first launches ran, session still correct' % name, flush=True)
        arm(1, name, N, ns, s1[name], 1 if N == 1 else 3)
        health(sess, ref, 't5_after_' + name)
    json.dump(dict(ref=ref, rows=rows), open(os.path.join(RAW, 't5_summary_%s.json' % stamp()), 'x'))
    print('\nsummary (SM0 victim; ratio = mean chunk clocks inside / alone)')
    for stage in (0, 1):
        for name, N, ns in PAIRS:
            for sm in (1, 2):
                for vn in VICTIMS:
                    rs = [r for r in rows if (r['stage'], r['rate'], r['sm'], r['victim']) == (stage, name, sm, vn)]
                    k = 'overlap' if N == 1 else 'inside'
                    print('T5 stage %d %-6s SM%d %-3s period %9.0f ns | time ratio %s | L1 hit %.4f -> %.4f' % (stage, name, sm, vn, med([r['period_ns'] for r in rs]),
                          'n/a   ' if N == 1 else '%.4f' % med([r[k]['clk'] / r['alone']['clk'] for r in rs]), med([r['alone']['hit'] for r in rs]), med([r[k]['hit'] for r in rs])))


if __name__ == '__main__': main()

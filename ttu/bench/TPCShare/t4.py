"""T4: a persistent plain CUDA victim on SM 0 while one RT block runs long queries on its TPC sibling (SM 1) or another TPC (SM 2). Own encoder group."""
import json, os, sys
from common import *

T8 = ['--clock', '--sync', '--smfilter', '--gtime', '--regs', '96', '--max-out', '93']
VICTIMS = {'lat': 0, 'l1': 1, 'dram': 2}
RT = {'68KB': ('par:1024:s', 20), '4MB': ('par:65536:s', 4)}


def run_rt(t1, tag, scene, warps, sm, victim=None):
    extra = ['--scene', scene, '--warps', str(warps), '--blocks', str(NSM), '--repeat', '30', '--sms', '%d,%d' % (sm, sm)] + (['--victim', '0:%d' % victim] if victim is not None else [])
    j = go(t1, tag, extra, blocks_ran=1)
    for l in j['launches']:
        for b in l['per_block']:
            if b['sm'] != sm or any(w[0] & 1 for w in b['res']): sys.exit('STOP wrong SM or result %s' % j['_file'])
    win = [(min(s for s, _ in b['gt']), max(e for _, e in b['gt'])) for l in j['launches'] for b in l['per_block']]
    rtc = med([e - s for l in j['launches'][1:] for b in l['per_block'] for s, e in b['warp_clk']])
    return j, win, rtc


def split(j, win):
    v = json.load(open(j['_file'] + '.victim'))
    if v['sm'] != 0: sys.exit('STOP victim on SM %d' % v['sm'])
    S = v['samples']; first = win[0][0]
    inside = [s for s in S if any(a <= s[0] and s[1] <= b for a, b in win)]
    alone = [s for s in S if s[1] < first - 100000]
    if len(inside) < 20 or len(alone) < 20: sys.exit('STOP too few samples: inside %d alone %d %s' % (len(inside), len(alone), j['_file']))
    f = lambda L: dict(n=len(L), clk=med([s[2] for s in L]), ns=med([s[1] - s[0] for s in L]), hit=sum(s[3] for s in L) / max(1, sum(s[4] for s in L)))
    return f(alone), f(inside)


def main():
    base1 = build('base', 1, BASE_FLAGS)
    t0, t1 = build('t8', 0, T8), build('t8', 1, T8)
    go(t0, 't4_s0', ['--warps', '1', '--blocks', str(NSM), '--repeat', '3', '--sms', '1,1', '--victim', '0:0'], blocks_ran=1)
    chk = hit_miss_check(base1, t1, 't4', extra=['--victim', '2:1'])
    rows = []
    for rep in range(3):
        for rn, (scene, w) in RT.items():
            for sm in (1, 2):
                _, _, alone_rt = run_rt(t1, 't4_rtalone_%s_sm%d_r%d' % (rn, sm, rep), scene, w, sm)
                for vn, vt in VICTIMS.items():
                    j, win, rtc = run_rt(t1, 't4_%s_%s_sm%d_r%d' % (vn, rn, sm, rep), scene, w, sm, vt)
                    a, i = split(j, win)
                    rows.append(dict(victim=vn, rt=rn, sm=sm, rep=rep, alone=a, inside=i, rt_cycles=rtc, rt_cycles_alone=alone_rt, window_ms=med([(b - x) / 1e6 for x, b in win])))
                    print(rep, vn, rn, sm, 'ratio %.3f hit %.3f->%.3f n %d/%d rt %.3f' % (i['clk'] / a['clk'], a['hit'], i['hit'], a['n'], i['n'], rtc / alone_rt), flush=True)
    json.dump(dict(checks=chk, rows=rows), open(os.path.join(RAW, 't4_summary_%s.json' % stamp()), 'x'))
    for vn in VICTIMS:
        for rn in RT:
            for sm in (1, 2):
                r = [x for x in rows if (x['victim'], x['rt'], x['sm']) == (vn, rn, sm)]
                print('T4 %-4s RT %-4s on SM%d: victim time %.3f (range %.3f to %.3f), alone clk %d, L1 hit %.3f -> %.3f, RT cycles with victim/without %.3f, window %.2f ms' % (vn, rn, sm, med([x['inside']['clk'] / x['alone']['clk'] for x in r]),
                      min(x['inside']['clk'] / x['alone']['clk'] for x in r), max(x['inside']['clk'] / x['alone']['clk'] for x in r), med([x['alone']['clk'] for x in r]), med([x['alone']['hit'] for x in r]), med([x['inside']['hit'] for x in r]),
                      med([x['rt_cycles'] / x['rt_cycles_alone'] for x in r]), med([x['window_ms'] for x in r])))


if __name__ == '__main__': main()

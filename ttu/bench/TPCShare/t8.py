"""T8: sibling aggregate at several L1 / shared memory splits of ttu_one. Own encoder group."""
import json, os
from common import *
from t3 import T8, M5, res_ok, blocks
from t7 import spans

SETTINGS = [('L16', ['--carve', '100']), ('L48', ['--carve', '50']), ('L80', []), ('L112', ['--smem', '1024'])]
SCENES = ['par:256:s', 'par:1024:s', 'ring:2048']


def main():
    base1 = build('base', 1, BASE_FLAGS)
    t0, t1 = build('t8', 0, T8), build('t8', 1, T8)
    m0, m1 = build('m5', 0, M5), build('m5', 1, M5)
    chk = {}
    for name, ex in SETTINGS:   # stage 0 with the setting, then hit and miss comparison of the setting against the plain build
        go(t0, 't8_s0_' + name, ['--warps', '20', '--blocks', str(NSM), '--repeat', '2', '--sms', '0,1'] + ex, blocks_ran=2)
        go(m0, 't8_s0m_' + name, ['--warps', '1', '--blocks', str(NSM), '--repeat', '2', '--sms', '1,0'] + ex, blocks_ran=2)
        chk[name] = [hit_miss_check(base1, t1, 't8_' + name, extra=ex), hit_miss_check(base1, m1, 't8m_' + name, extra=ex)]

    def run(binp, tag, scene, warps, sms, ex, rep):
        j = go(binp, tag, ['--scene', scene, '--warps', str(warps), '--blocks', str(NSM), '--repeat', str(rep), '--sms', sms] + ex, blocks_ran=1 if sms.split(',')[0] == sms.split(',')[1] else 2); res_ok(j, 0)
        return j
    rows = []
    for rep in range(3):
        for name, ex in SETTINGS:
            for sc in SCENES:
                tag = 't8_%s_%s' % (name, sc.replace(':', ''))
                solo = spans(run(t1, tag + '_solo_r%d' % rep, sc, 20, '0,0', ex, 6))[0][0]
                for where, sms in (('sib', '0,1'), ('other', '0,2')):
                    sp, ov = spans(run(t1, tag + '_%s_r%d' % (where, rep), sc, 20, sms, ex, 6))
                    rows.append(dict(setting=name, scene=sc, rep=rep, where=where, solo=solo, agg=sum(solo / v for v in sp.values()), overlap=ov))
            for sc in SCENES[:2]:
                tag = 't8w_%s_%s' % (name, sc.replace(':', ''))
                cold = med([p[0]['warp_clk'][0][1] - p[0]['warp_clk'][0][0] for p in blocks(run(m1, tag + '_alone_r%d' % rep, sc, 1, '0,0', ex, 11))])
                warm = med([p[0]['warp_clk'][0][1] - p[0]['warp_clk'][0][0] for p in blocks(run(m1, tag + '_warm_r%d' % rep, sc, 1, '1,0', ex, 11))])
                rows.append(dict(setting=name, scene=sc, rep=rep, where='warm', solo=cold, agg=1 - warm / cold, overlap=None))
    json.dump(dict(checks=chk, rows=rows), open(os.path.join(RAW, 't8_summary_%s.json' % stamp()), 'x'))
    for sc in SCENES:
        for name, _ in SETTINGS:
            g = lambda w, k='agg': [r[k] for r in rows if (r['setting'], r['scene'], r['where']) == (name, sc, w)]
            print('%-11s %-4s solo span %7d | sib %.3f (ov %.2f) | other %.3f | warm saved %s' % (sc, name, med(g('sib', 'solo')), med(g('sib')), med(g('sib', 'overlap')), med(g('other')), '%.3f' % med(g('warm')) if g('warm') else '-'))


if __name__ == '__main__': main()

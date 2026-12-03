"""T3: (a) does SM 0 save when its sibling SM 1 traced the BVH first; (b) siblings tracing one BVH against two copies. Own encoder group."""
import json, os, sys
from common import *

M5 = ['--clock', '--smfilter', '--gtime', '--sleepb', '900000', '--regs', '96', '--max-out', '93']
T8 = ['--clock', '--sync', '--smfilter', '--gtime', '--regs', '96', '--max-out', '93']


def res_ok(j, hit):
    for l in j['launches']:
        for b in l['per_block']:
            for w in b['res']:
                if (w[0] & 1) != hit: sys.exit('STOP wrong result %s %s' % (j['_file'], b))


def blocks(j):
    for l in j['launches'][1:]:
        yield {b['sm']: b for b in l['per_block']}


def scene2_check(t1, base1):
    for scene, hit in (('tri1', 1), ('par:1024:s', 0)):
        ref = go(base1, 't3_s2_base', ['--scene', scene, '--warps', '1', '--repeat', '3'], blocks_ran=1)
        v = go(t1, 't3_s2_var', ['--scene', scene, '--scene2', scene, '--warps', '1', '--blocks', str(NSM), '--repeat', '3', '--sms', '0,1'], blocks_ran=2)
        o = ref['out'][0]; want = [o[3], o[44], o[45]]
        got = [[b['res'][0][0], b['res'][0][3], b['res'][0][4]] for l in v['launches'] for b in l['per_block']]
        print('  scene2 check', scene, 'base', want, 'variant distinct', sorted(map(tuple, got)) and sorted(set(map(tuple, got))), flush=True)
        if any(g != want for g in got) or (want[0] & 1) != hit: sys.exit('STOP scene2 variant differs on %s' % scene)


def part_a(m1):
    rows = []
    for rep in range(3):
        for scene in ('par:256:s', 'par:1024:s', 'par:4096:s'):
            for arm, sms, extra, nb in (('alone', '0,0', [], 1), ('sibling', '1,0', [], 2), ('other_tpc', '2,0', [], 2), ('sibling_copy', '1,0', ['--scene2', scene], 2)):
                j = go(m1, 't3a_%s_%s_r%d' % (scene.replace(':', ''), arm, rep), ['--scene', scene, '--warps', '1', '--blocks', str(NSM), '--repeat', '11', '--sms', sms] + extra, blocks_ran=nb)
                res_ok(j, 0)
                warm = int(sms.split(',')[0])
                cy, gaps = [], []
                for p in blocks(j):
                    s, e = p[0]['warp_clk'][0]; cy.append(e - s)
                    if nb == 2: gaps.append(p[0]['gt'][0][0] - p[warm]['gt'][0][1])
                rows.append(dict(scene=scene, arm=arm, rep=rep, cycles=med(cy), min_gap_ns=min(gaps) if gaps else None))
    for scene in ('par:256:s', 'par:1024:s', 'par:4096:s'):
        v = {a: med([r['cycles'] for r in rows if r['scene'] == scene and r['arm'] == a]) for a in ('alone', 'sibling', 'other_tpc', 'sibling_copy')}
        gap = min(r['min_gap_ns'] for r in rows if r['scene'] == scene and r['min_gap_ns'] is not None)
        print('(a) %-11s cycles %s saved %s | smallest warmer end to tracer start %d ns' % (scene, v, {a: round(1 - v[a] / v['alone'], 3) for a in v if a != 'alone'}, gap), flush=True)
    return rows


def part_b(t1):
    rows = []
    for rep in range(3):
        for scene in ('par:1024:s', 'par:8192:s', 'par:16384:s'):
            for w in (1, 4):
                for arm, sms, extra, nb in (('alone0', '0,0', [], 1), ('sib_same', '0,1', [], 2), ('sib_two', '0,1', ['--scene2', scene], 2), ('oth_same', '0,2', [], 2), ('oth_two', '0,2', ['--scene2', scene], 2)):
                    j = go(t1, 't3b_%s_w%d_%s_r%d' % (scene.replace(':', ''), w, arm, rep), ['--scene', scene, '--warps', str(w), '--blocks', str(NSM), '--repeat', '6', '--sms', sms] + extra, blocks_ran=nb)
                    res_ok(j, 0)
                    spans, ov = [], []
                    for p in blocks(j):
                        spans.append(sum(max(e for _, e in b['warp_clk']) - min(s for s, _ in b['warp_clk']) for b in p.values()) / len(p))
                        if nb == 2:
                            g = [(min(s for s, _ in b['gt']), max(e for _, e in b['gt'])) for b in p.values()]
                            ov.append(max(0, min(g[0][1], g[1][1]) - max(g[0][0], g[1][0])) / max(g[0][1] - g[0][0], g[1][1] - g[1][0]))
                    rows.append(dict(scene=scene, warps=w, arm=arm, rep=rep, span=med(spans), overlap=med(ov) if ov else None))
    for scene in ('par:1024:s', 'par:8192:s', 'par:16384:s'):
        for w in (1, 4):
            g = lambda a, k='span': med([r[k] for r in rows if r['scene'] == scene and r['warps'] == w and r['arm'] == a])
            print('(b) %-12s w%d alone %.0f | sibling same %.2fx two %.2fx R %.3f overlap %.2f %.2f | other TPC same %.2fx two %.2fx R %.3f' % (scene, w, g('alone0'), g('sib_same') / g('alone0'), g('sib_two') / g('alone0'), g('sib_two') / g('sib_same'),
                  g('sib_same', 'overlap'), g('sib_two', 'overlap'), g('oth_same') / g('alone0'), g('oth_two') / g('alone0'), g('oth_two') / g('oth_same')), flush=True)
    return rows


def main():
    base1 = build('base', 1, BASE_FLAGS)
    m0, m1 = build('m5', 0, M5), build('m5', 1, M5)
    t1 = build('t8', 1, T8)
    go(m0, 't3_s0', ['--warps', '1', '--blocks', str(NSM), '--repeat', '2', '--sms', '1,0'], blocks_ran=2)
    go(build('t8', 0, T8), 't3_s0_s2', ['--warps', '1', '--blocks', str(NSM), '--repeat', '2', '--sms', '0,1', '--scene2', 'tri1'], blocks_ran=2)
    chk = hit_miss_check(base1, m1, 't3_m5')
    scene2_check(t1, base1)
    a = part_a(m1)
    json.dump(dict(checks=chk, rows=a), open(os.path.join(RAW, 't3a_summary_%s.json' % stamp()), 'x'))
    b = part_b(t1)
    json.dump(dict(rows=b), open(os.path.join(RAW, 't3b_summary_%s.json' % stamp()), 'x'))


if __name__ == '__main__': main()

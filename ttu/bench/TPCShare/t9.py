"""T9: L1 traffic of the traversal unit on the F513 scenes, ncu, one pass per run. Own encoder builds as T7. Raw: JSON and ncu CSV, new names."""
import csv, glob, io, json, os, subprocess, sys
from common import *
from t3 import T8, res_ok, blocks

NCU = os.path.join(ENV['CUDA_HOME'], 'bin', 'ncu')
PEAKBIN = '/dev/shm/tps/h/l1peak'
GROUPS = {'sec': 'l1tex__t_sectors,l1tex__t_sectors_pipe_lsu,l1tex__t_sectors_pipe_tex,l1tex__t_sectors_lookup_hit',
          'acc': 'l1tex__t_set_accesses,l1tex__t_set_accesses_pipe_lsu,l1tex__t_set_accesses_pipe_tex,l1tex__t_output_wavefronts',
          'bank': 'l1tex__data_bank_reads',
          'req': 'l1tex__t_requests,l1tex__t_requests_pipe_lsu,l1tex__t_requests_pipe_tex'}   # req needs 5 passes (kernel replay): run last
ONE = ['sec', 'acc', 'bank']
PAIRS = [('ring:1024', 'par:128:s'), ('ring:2048', 'par:256:s')]
W = 20; REP = 4


def rows(path):
    t = open(path).read(); r = list(csv.reader(io.StringIO(t[t.index('"ID"'):])))
    out = []
    for x in r[2:]:
        if not x or not x[0].isdigit(): continue
        d = {h: float(v.replace(',', '')) for h, v in zip(r[0], x) if h.startswith(('l1tex__', 'profiler__replayer_passes'))}
        if d['profiler__replayer_passes'] != 1 and 'l1tex__t_requests.sum' not in d: sys.exit('STOP: more than one replay pass %s' % path)
        out.append(d)
    return out


def metrics(g): return GROUPS[g] + ',profiler__replayer_passes'


def prof(binp, tag, g, extra, blocks_ran, nrows):
    c = os.path.join(RAW, '%s_%s_%s.csv' % (tag, g, stamp()))
    assert not os.path.exists(c)
    j = go(binp, tag + '_' + g, extra + ['--ncu', metrics(g), '--ncu-out', c], blocks_ran=blocks_ran)
    r = rows(c)
    if len(r) != nrows: sys.exit('STOP: %d ncu rows, expected %d: %s' % (len(r), nrows, c))
    return j, r


def calibrate():
    out = []
    for g in GROUPS:
        for mode in (1, 2, 3, 4):
            idle()
            c = os.path.join(RAW, 't9_peak_m%d_%s_%s.csv' % (mode, g, stamp())); assert not os.path.exists(c)
            p = subprocess.run(['timeout', '-k', '2', '30', NCU, '--cache-control', 'none', '--clock-control', 'none', '--metrics', metrics(g), '--csv', '--page', 'raw', '--log-file', c, PEAKBIN, '0', str(mode)],
                               capture_output=True, text=True, env=dict(ENV, CUDA_VISIBLE_DEVICES='1', CUDA_DEVICE_ORDER='PCI_BUS_ID'))
            if p.returncode: sys.exit('STOP calibration ' + p.stdout + p.stderr)
            k = json.loads(next(l for l in p.stdout.splitlines() if l.startswith('{')))
            r = rows(c)[0]
            out.append(dict(mode=mode, group=g, span=k['span'], per_cycle={m[:-4]: v / k['span'] for m, v in r.items() if m.endswith('.max') and 'pipe' not in m and 'profiler' not in m}))
    return out


def main():
    cal = calibrate()
    peak = {}
    for r in cal:
        for m, v in r['per_cycle'].items(): peak[m] = max(peak.get(m, 0), v)
    peak['plain requests'] = peak.get('l1tex__t_requests', 0)
    peak['l1tex__t_requests'] = 12.0   # ncu peak_sustained per L1 (predictions amendment)
    print('peaks per cycle per L1', peak, flush=True)
    base1 = build('base', 1, BASE_FLAGS)
    t0, t1 = build('t8', 0, T8), build('t8', 1, T8)
    a0 = ['--warps', str(W), '--blocks', str(NSM), '--repeat', str(REP), '--sms', '0,1', '--scene', 'ring:1024', '--scene2', 'par:128:s']
    s0, chk, res = {}, {}, []
    for phase, groups, reps in (('one_pass', ONE, 3), ('replay', ['req'], 1)):
        for g in groups:
            s0[g] = prof(t0, 't9_s0', g, a0, 2, REP)[1]
        for g in groups:
            chk[g] = hit_miss_check(base1, t1, 't9_' + g, extra=lambda sc, g=g: ['--ncu', metrics(g), '--ncu-out', os.path.join(RAW, 't9_chk_%s_%s_%s.csv' % (sc.replace(':', ''), g, stamp()))])
        for rep in range(reps):
            for pi, (B_, T_) in enumerate(PAIRS):
                sc = {'B': B_, 'T': T_}
                arms = [('solo', 'B', '0,0'), ('solo', 'T', '0,0')] + [(w, a, s) for w, s in (('sib', '0,1'), ('other', '0,2')) for a in ('BB', 'TT', 'BT', 'TB')]
                for where, arm, sms in arms:
                    n = len(arm)
                    two = n == 2 and arm[0] != arm[1]
                    ex = ['--scene', sc[arm[0]], '--warps', str(W), '--blocks', str(NSM), '--repeat', str(REP), '--sms', sms] + (['--scene2', sc[arm[1]]] if two else [])
                    for g in groups:
                        j, r = prof(t1, 't9_p%d_%s_%s_r%d' % (pi, where, arm, rep), g, ex, n, REP)
                        res_ok(j, 0)
                        if j['ref'][0]['hit'] or (two and j['ref2']['hit']): sys.exit('STOP OptiX hit %s' % j['_file'])
                        span, ov = [], []
                        for p in blocks(j):
                            span.append(min(max(e for _, e in b['warp_clk']) - min(s for s, _ in b['warp_clk']) for b in p.values()))
                            if n == 2:
                                gt = [(min(s for s, _ in b['gt']), max(e for _, e in b['gt'])) for b in p.values()]
                                ov.append(max(0, min(gt[0][1], gt[1][1]) - max(gt[0][0], gt[1][0])) / max(gt[0][1] - gt[0][0], gt[1][1] - gt[1][0]))
                        m = {k: med([x[k] for x in r[1:]]) for k in r[0]}   # first launch of the process dropped
                        res.append(dict(pair=pi, where=where, arm=arm, rep=rep, group=g, span=med(span), overlap=med(ov) if ov else None, rays=n * W * 32, counts=m, file=j['_file']))
                print('done %s pair %d rep %d' % (phase, pi, rep), flush=True)
        json.dump(dict(calibration=cal, peak=peak, stage0=s0, checks=chk, rows=res), open(os.path.join(RAW, 't9_%s_%s.json' % (phase, stamp())), 'x'))
    report(sorted(glob.glob(os.path.join(RAW, 't9_replay_*.json')))[-1])


def report(path):
    d = json.load(open(path)); peak = d['peak']
    for g, r in d['stage0'].items():
        r = r[-1]; print('stage 0 %s:' % g, {k: int(v) for k, v in r.items() if k.endswith('.sum') and 'profiler' not in k})
    name = {'sec': 'l1tex__t_sectors', 'req': 'l1tex__t_requests', 'bank': 'l1tex__data_bank_reads', 'acc': 'l1tex__t_set_accesses'}
    for pi, (B_, T_) in enumerate(PAIRS):
        print('pair %d: B %s T %s' % (pi, B_, T_))
        for where, arm in [('solo', 'B'), ('solo', 'T')] + [(w, a) for w in ('sib', 'other') for a in ('BB', 'TT', 'BT', 'TB')]:
            line, U = {}, []
            for g, m in name.items():
                rr = [x for x in d['rows'] if (x['pair'], x['where'], x['arm'], x['group']) == (pi, where, arm, g)]
                c = lambda x, k: x['counts'][k]
                trav = lambda x: c(x, m + '.sum') - ((c(x, m + '_pipe_lsu.sum') + c(x, m + '_pipe_tex.sum')) if g != 'bank' else 0)
                if g == 'req':   # rates over the one pass (sector run) span: replayed launches' own timers are not used
                    sp = med([x['span'] for x in d['rows'] if (x['pair'], x['where'], x['arm'], x['group']) == (pi, where, arm, 'sec')]); rr = [dict(x, span=sp) for x in rr]
                if g != 'bank':
                    line[g + '/ray'] = med([trav(x) / x['rays'] for x in rr]); line[g + ' lsu/ray'] = med([c(x, m + '_pipe_lsu.sum') / x['rays'] for x in rr]); line[g + ' tex'] = med([c(x, m + '_pipe_tex.sum') for x in rr])
                else:
                    line['bank/ray(all)'] = med([c(x, m + '.sum') / x['rays'] for x in rr])
                line[g + '/cyc busiest'] = med([c(x, m + '.max') / x['span'] for x in rr]); line[g + ' %'] = 100 * line[g + '/cyc busiest'] / peak[m]
                if g != 'acc': U.append(line[g + ' %'])
                line[g + ' max/sum'] = med([c(x, m + '.max') / c(x, m + '.sum') for x in rr])
                if g == 'acc': line['wavefronts/ray(all)'] = med([c(x, 'l1tex__t_output_wavefronts.sum') / x['rays'] for x in rr])
                if g == 'sec': line['hit'] = med([c(x, 'l1tex__t_sectors_lookup_hit.sum') / c(x, m + '.sum') for x in rr]); line['span'] = med([x['span'] for x in rr]); line['ov'] = med([x['overlap'] or 1 for x in rr])
            print(' %-5s %-2s U %.1f | ' % (where, arm, max(U)) + ' '.join('%s=%.3g' % (k, v) for k, v in line.items()))


if __name__ == '__main__':
    report(sys.argv[2]) if sys.argv[1:2] == ['report'] else main()

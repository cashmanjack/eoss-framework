"""Kill test of sampled warp timing on the synthetic scenes (predictions: model/predictions_sampled.md).

    run_synth.py prepare WORK                     CPU only: host, ptx, words, plain / clock / sampled builds, check_seq ALL PASS on every build
    run_synth.py run WORK OUTDIR STAGE WARPS...   GPU, through ttu/harness/setup3/run.py (check marker, idle GPU, timeout -k 2 30). STOP at the first fault or wrong result.
Per warp count and scene (depth 1, 2, 3 hit rays, and the miss ray scene par:1024:s): plain build 1 launch, each sampled build 1 launch, then 11 launches (first dropped)
of plain, clock (truth), each sampled build (sampled warp 0 and the last warp), and the clock build again (A/A). Raw files are timestamped and never overwritten."""
import json, os, statistics as st, subprocess, sys, time
if __name__ == '__main__': sys.exit('dropped 2026-12-03 (F518, F522): record only')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
S3 = ROOT + '/ttu/harness/setup3'; VENV = os.path.expanduser('~/eoss/.venv/bin/python'); PY = '/usr/bin/python3'
SCENES = [('d1', 'tri1', 'tri:0'), ('d2', 'grid:144', 'tri:72'), ('d3', 'grid:2500', 'tri:1250'), ('miss', 'par:1024:s', 'hit')]
REGS = ['--remap', '--compact-out', '--sync', '--regs', '64']


def sh(c, **kw): return subprocess.run(c, capture_output=True, text=True, **kw)
def stop(msg, p=None): sys.exit('STOP: ' + msg + (('\n' + p.stdout[-2500:] + p.stderr[-1500:]) if p is not None else ''))


def check(b):
    k = sh([VENV, S3 + '/check_seq.py', b])
    if not (k.stdout.strip().splitlines() or [''])[-1].startswith('ALL PASS'): stop('check_seq ' + b, k)
    print('check_seq ALL PASS', b, flush=True)


def prepare(w):
    os.makedirs(w, exist_ok=True)
    nvcc = os.path.expanduser('~/opt/cuda-12.8/bin/nvcc'); inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    c = sh([nvcc, '-O2', '-arch=sm_89', inc, '-o', w + '/setup3', S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml']); c.returncode and stop('host', c)
    c = sh([nvcc, '-O2', '-arch=sm_89', '-ptx', inc, '-o', w + '/setup3_dev.ptx', S3 + '/setup3_dev.cu']); c.returncode and stop('ptx', c)
    sys.path.insert(0, ROOT + '/bittu/compute'); import validate_gpu; validate_gpu.words_txt(w + '/words.txt')
    for s in (0, 1):
        for kind, extra in (('plain', []), ('clk', ['--clock'])):
            o = '%s/%s_s%d' % (w, kind, s); c = sh([VENV, S3 + '/build_patch.py', '--stage', str(s), '--bin', w + '/setup3', '--out', o] + REGS + extra); c.returncode and stop('build_patch', c); check(o)
        for sw in (0, 3, 15, 31):
            o = '%s/smp%d_s%d' % (w, sw, s); c = sh([VENV, HERE + '/clone.py', '--base', '%s/plain_s%d' % (w, s), '--out', o, '--warp', str(sw)]); c.returncode and stop('clone', c); check(o)


def run_one(b, scene, ray, warps, rep, out, stage):
    env = dict(os.environ, TTU_GPU=os.environ.get('TTU_GPU', '1')); env.pop('CUDA_VISIBLE_DEVICES', None)
    p = sh([PY, S3 + '/run.py', b, ray, 'zero', out, '--scene', scene, '--warps', str(warps), '--repeat', str(rep)], env=env)
    if p.returncode or 'ttu_one: no error' not in p.stdout or 'exit 0' not in p.stdout: stop('run failed: %s %s w%d' % (b, scene, warps), p)
    j = json.load(open(out))
    if stage:
        a = sh([VENV, S3 + '/analyze.py', out, '1'])
        if a.returncode: stop('analyze ' + out, a)
    L = j['launches']
    if len(L) != rep or not all(l['same_as_first'] and l['ran'] == 1 for l in L): stop('launches differ or a block did not run: ' + out)
    res = {tuple(tuple(x) for x in l['per_block'][0]['res']) for l in L}
    if len(res) != 1: stop('results differ between launches: ' + out)
    return j, res.pop()


def clocks(j, w):
    return st.median(l['per_block'][0]['warp_clk'][w][1] - l['per_block'][0]['warp_clk'][w][0] for l in j['launches'][1:])


def run(work, outdir, stage, warps_list):
    ts = time.strftime('%Y%m%dT%H%M%S'); rows = []
    sumf = open(os.path.join(outdir, 'summary_s%d_%s.jsonl' % (stage, ts)), 'x')
    for W in warps_list:
        sws = sorted({0, W - 1})
        for tag, scene, ray in SCENES:
            o = lambda n: os.path.join(outdir, 's%d_w%d_%s_%s_%s.json' % (stage, W, tag, n, ts))
            b = lambda n: '%s/%s_s%d' % (work, n, stage)
            _, r0 = run_one(b('plain'), scene, ray, W, 1, o('plain1'), stage)
            for s in sws:
                _, r = run_one(b('smp%d' % s), scene, ray, W, 1, o('smp%d_1' % s), stage)
                if r != r0: stop('sampled build result differs from the base (1 launch) %s w%d' % (tag, W))
            runs = {}
            for name, bn in [('plain', 'plain'), ('clk', 'clk')] + [('smp%d' % s, 'smp%d' % s) for s in sws] + [('clk2', 'clk')]:
                runs[name], r = run_one(b(bn), scene, ray, W, 11, o(name), stage)
                if r != r0: stop('%s result differs from the base %s w%d' % (name, tag, W))
            truth = [clocks(runs['clk'], w) for w in range(W)]; again = [clocks(runs['clk2'], w) for w in range(W)]
            ms = {n: st.median(l['ms'] for l in runs[n]['launches'][1:]) for n in runs}
            row = dict(stage=stage, warps=W, scene=tag, truth=truth, truth_again=again, truth_median=st.median(truth), ms=ms, results_equal=True, sampled={})
            for s in sws:
                v = clocks(runs['smp%d' % s], s)
                row['sampled'][s] = dict(cycles=v, over_same_warp=v / truth[s], over_median=v / st.median(truth), aa=again[s] / truth[s],
                                         per_launch=[l['per_block'][0]['warp_clk'][s][1] - l['per_block'][0]['warp_clk'][s][0] for l in runs['smp%d' % s]['launches']])
            print('s%d w%-2d %-4s truth median %7.0f (min %.0f max %.0f) | ' % (stage, W, tag, row['truth_median'], min(truth), max(truth))
                  + ' | '.join('warp %d: %.0f, /same %.3f /median %.3f, A/A %.3f' % (s, x['cycles'], x['over_same_warp'], x['over_median'], x['aa']) for s, x in row['sampled'].items())
                  + ' | ms ' + ' '.join('%s %.4f' % kv for kv in ms.items()), flush=True)
            sumf.write(json.dumps(row) + '\n'); sumf.flush()


if __name__ == '__main__':
    if sys.argv[1] == 'prepare': prepare(sys.argv[2])
    else: run(sys.argv[2], sys.argv[3], int(sys.argv[4]), [int(x) for x in sys.argv[5:]])

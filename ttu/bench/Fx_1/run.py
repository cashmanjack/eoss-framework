"""Rehosted kernel fixes of F542 (predictions: model/predictions_fx.md). build_rtnn.py --fix 0..3 (cumulative), timing builds, check_seq, rtnn_run.py preconditions. GPU 1.
Raw files go to /local/scratch/a/cashman3/raw/fx (home quota), no GAS dumps.

    run.py build N... | s0 N... | check N... | time N... | ncu N..."""
import csv, io, json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'Prof_1'))
import importlib.util
sp = importlib.util.spec_from_file_location('prof', os.path.join(HERE, '..', 'Prof_1', 'run.py')); P = importlib.util.module_from_spec(sp); sp.loader.exec_module(P)

TOP = '/dev/shm/fx'; RAW = '/local/scratch/a/cashman3/raw/fx'
P.RAW = RAW; P.ENV['RTNN_NO_GAS'] = '1'
HOST_OPTS = {0: [], 1: [], 2: ['--recpts'], 3: ['--recpts', '--compact']}
# name: (points, r, seed, queries are the points, warps, blocks)
GEOM = {'C1w1': (4096, 0.08, 7, True, 1, 1), 'miss': (4096, 0.0005, 21, False, 8, 16), 'C1': (4096, 0.08, 7, True, 8, 16), 'C3': (65536, 0.03, 9, True, 8, 256), 'BIG': (262144, 0.021, 12, True, 8, 1024)}


def opts(g):
    n, r, seed, q, w, b = GEOM[g]
    return ['--pts', str(n), '--r', str(r), '--seed', str(seed), '--warps', str(w), '--blocks', str(b)] + (['--qpts'] if q else [])


def binp(fix, stage):
    return '%s/k%d_s%d' % (TOP, fix, stage)


def build(fixes):
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + P.RE, '-o', TOP + '/rtnn_host', P.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=P.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + P.RE, '-o', TOP + '/rtnn_dev.ptx', P.RE + '/rtnn_dev.cu'], check=True, env=P.ENV, capture_output=True)
    sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
    t = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(t); t.loader.exec_module(T)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for f in fixes:
        for stage in (0, 1):
            out = binp(f, stage)
            p = subprocess.run([P.VENV, P.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', out, '--rounds', '1' if stage == 0 else '100', '--timing', '--fix', str(f)], capture_output=True, text=True, env=P.ENV)
            if p.returncode: sys.exit(p.stdout + p.stderr)
            c = subprocess.run([P.VENV, P.S3 + '/check_seq.py', out], capture_output=True, text=True, env=P.ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s%s' % (out, c.stdout[-3000:], c.stderr[-2000:]))
            print('fix', f, 'stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def run(fix, stage, g, label, extra):
    j = P.ours(binp(fix, stage), label, ['--mode', 'real' if stage else 'inject', '--stats-only'] + HOST_OPTS[fix] + opts(g) + extra)
    if stage and (j['ttu_status'] != 'no error' or j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['unfinished']):
        sys.exit('STOP: wrong result %s %s %s' % (label, j['bad_ours_vs_optix'], j['bad_ours_vs_cpu']))
    if not stage and (j['ttu_status'] != 'no error' or j['bad_ours_vs_cpu'] or j['unfinished']):
        sys.exit('STOP: stage 0 inject wrong %s %s' % (label, j['bad_ours_vs_cpu']))
    return j


def s0(fixes):
    for f in fixes:
        for g in ('C1w1', 'miss', 'C1', 'C3', 'BIG'):
            run(f, 0, g, 's0_k%d_%s' % (f, g), [])
            print('fix', f, 'stage 0', g, 'ok', flush=True)


def check(fixes):
    """Smallest launch first; every variant against the base build on queries with neighbours (C1) and without (miss), then the two inputs."""
    for g in ('C1w1', 'miss', 'C1', 'C3', 'BIG'):
        base = run(0, 1, g, 'chk_k0_%s' % g, [])
        for f in fixes:
            j = run(f, 1, g, 'chk_k%d_%s' % (f, g), [])
            keys = ('checked', 'mean_sessions', 'sessions_max', 'mean_neighbours', 'lane_efficiency', 'order_equal', 'sessions_eq_candidates', 'sessions_eq_candidates_plus1', 'sessions_other')
            diff = [k for k in keys if j[k] != base[k]]
            print('fix %d %-5s exact vs OptiX and CPU; neighbours %.2f/query, sessions %.2f; differs from base in: %s' % (f, g, j['mean_neighbours'], j['mean_sessions'], diff or 'nothing'), flush=True)
            if diff: sys.exit('STOP: variant differs from base')


def timing(fixes):
    for g in ('C3', 'BIG'):
        for rep in range(3):
            for f in fixes:
                j = run(f, 1, g, 'time_k%d_%s_r%d' % (f, g, rep), ['--repeat', '7', '--optix-repeat', '21'])
                o, x = st.median(j['ttu_ms'][1:]), st.median(j['optix_ms'][1:])
                print('%s fix %d rep %d: ours %.4f ms, OptiX %.4f ms, ratio %.3f' % (g, f, rep, o, x, o / x), flush=True)


def ncu(fixes):
    for g in ('BIG', 'C3'):
        for f in fixes:
            for name, m in P.GROUPS.items():
                out = '%s/ncu_k%d_%s_%s_%s.csv' % (RAW, f, g, name, P.stamp())
                run(f, 1, g, 'ncu_k%d_%s_%s' % (f, g, name), ['--repeat', '1', '--ncu', ','.join(m), '--ncu-out', out])
                r = P.table(out)[-1]
                n = GEOM[g][0]
                v = {k: float(r[k].replace(',', '')) for k in m}
                print('NCU', g, 'fix', f, name, json.dumps({k.replace('smsp__average_warps_issue_stalled_', '').replace('_per_issue_active.ratio', ''): round(x / n if name == 'mem' or k == 'smsp__inst_executed.sum' else x, 2) for k, x in v.items()}), flush=True)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'build': build, 's0': s0, 'check': check, 'time': timing, 'ncu': ncu}[sys.argv[1]]([int(a) for a in sys.argv[2:]])

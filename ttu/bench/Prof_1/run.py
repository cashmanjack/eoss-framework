"""Profile of the rehosted RTNN style search kernel against OptiX (same harness, same GAS) and against the RTNN program (predictions: model/predictions_prof1.md).
Inputs C3 (65,536 points, r 0.03, seed 9) and BIG (262,144, r 0.021, seed 12) of F502; queries = the points. GPU 1. The kernel is the checked build of ttu/rehost
(build_rtnn.py), run only through ttu/rehost/rtnn_run.py.

    run.py build | s0
    run.py time          ours (timing build) at 4, 8, 16 warps per block, harness OptiX, RTNN
    run.py ncu           ncu: ours, harness OptiX, RTNN
    run.py report"""
import csv, glob, io, json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
TOP = '/dev/shm/prof1'; RAW = os.path.join(ROOT, 'notes', 'prof1'); RE = os.path.join(ROOT, 'ttu', 'rehost'); S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3')
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); CUDA = os.path.expanduser('~/opt/cuda-12.8')
RTNN = os.path.expanduser('~/thirdparty/div1/rtnn/src/build/bin/optixNSearch')
INPUTS = {'C3': (65536, 0.03, 9), 'BIG': (262144, 0.021, 12)}
ENV = dict(os.environ, TTU_GPU='1', PATH=CUDA + '/bin:' + os.environ['PATH']); ENV.pop('CUDA_VISIBLE_DEVICES', None)
GROUPS = {
    'work': ['gpu__time_duration.sum', 'sm__cycles_active.avg', 'sm__cycles_active.sum', 'sm__warps_active.avg.per_cycle_active', 'smsp__inst_executed.sum', 'smsp__thread_inst_executed.sum', 'sm__sass_thread_inst_executed_op_memory_pred_on.sum',
             'sm__sass_thread_inst_executed_op_integer_pred_on.sum', 'sm__sass_thread_inst_executed_ops_fadd_fmul_ffma_pred_on.sum', 'sm__sass_thread_inst_executed_op_control_pred_on.sum'],
    'stall': ['smsp__average_warps_issue_stalled_%s_per_issue_active.ratio' % s for s in ('long_scoreboard', 'long_scoreboard_pipe_l1tex', 'short_scoreboard', 'wait', 'not_selected', 'selected', 'barrier', 'lg_throttle', 'mio_throttle', 'math_pipe_throttle', 'branch_resolving', 'no_instruction', 'drain', 'misc')],
    'mem': ['l1tex__t_sectors.sum', 'l1tex__t_sectors_pipe_lsu.sum', 'l1tex__t_sectors_lookup_hit.sum', 'l1tex__t_sectors_pipe_lsu_lookup_hit.sum', 'lts__t_sectors.sum', 'dram__sectors.sum'],
}


def stamp():
    return time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (time.time_ns() // 1000 % 1000000)


def idle():
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip():
        sys.exit('STOP: GPU not empty')


def opts(name, warps):
    n, r, seed = INPUTS[name]
    return ['--pts', str(n), '--r', str(r), '--seed', str(seed), '--qpts', '--warps', str(warps), '--blocks', str(n // (32 * warps))]


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + RE, '-o', TOP + '/rtnn_host', RE + '/rtnn_host.cu', '-lcuda'], check=True, env=ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + RE, '-o', TOP + '/rtnn_dev.ptx', RE + '/rtnn_dev.cu'], check=True, env=ENV, capture_output=True)
    sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
    import importlib.util
    sp = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for name, flags in (('k_time', ['--timing']), ('k_full', [])):
        for stage in (0, 1):
            out = '%s/%s_s%d' % (TOP, name, stage)
            p = subprocess.run([VENV, RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', out, '--rounds', '1' if stage == 0 else '100'] + flags, capture_output=True, text=True, env=ENV)
            if p.returncode: sys.exit(p.stdout + p.stderr)
            c = subprocess.run([VENV, S3 + '/check_seq.py', out], capture_output=True, text=True, env=ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
            print(name, 'stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16])


def ours(binp, label, extra):
    idle()
    p = subprocess.run([VENV, RE + '/rtnn_run.py', binp, RAW, label] + extra, capture_output=True, text=True, env=ENV, timeout=90)
    m = re.search(r'raw file (\S+)', p.stdout)
    if p.returncode or 'exit 0' not in p.stdout or not m:
        sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(m[1])); j['_log'] = p.stdout
    return j


def s0():
    for name in INPUTS:
        ours(TOP + '/k_time_s0', 's0_%s' % name, ['--mode', 'inject', '--stats-only'] + opts(name, 8)); print('stage 0', name, 'ok')
    ours(TOP + '/k_full_s0', 's0_full', ['--mode', 'inject', '--stats-only'] + opts('C3', 8)); print('stage 0 full ok')


def rtnn_cmd(name, ptsf):
    n, r, seed = INPUTS[name]
    return [RTNN, '-f', ptsf, '-r', str(r), '-k', '50', '-p', '0', '-s', '0', '-m', '0', '-d', '0']


def rtnn_env():
    e = dict(ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1', RTNN_DRAM_GB='11.5958'); e['LD_LIBRARY_PATH'] = CUDA + '/lib64:' + e.get('LD_LIBRARY_PATH', '')
    return e


def pts_file(name):
    f = '%s/%s.pts' % (TOP, name)
    if not os.path.exists(f):
        n, r, seed = INPUTS[name]
        ours(TOP + '/k_time_s0', 'pts_%s' % name, ['--mode', 'real', '--stats-only', '--optix-only', '--pts', str(n), '--r', str(r), '--seed', str(seed), '--dump-pts', f])
    return f


def time_():
    for name in INPUTS:
        for w in (8, 4, 16):
            j = ours(TOP + '/k_time_s1', 'time_%s_w%d' % (name, w), ['--mode', 'real', '--stats-only', '--repeat', '7', '--optix-repeat', '21'] + opts(name, w))
            print(name, 'warps', w, 'ours ms', round(st.median(j['ttu_ms'][1:]), 4), 'optix ms', round(st.median(j['optix_ms'][1:]), 4), 'bad', j['bad_ours_vs_optix'], j['bad_ours_vs_cpu'], flush=True)
        j = ours(TOP + '/k_full_s1', 'full_%s' % name, ['--mode', 'real', '--stats-only', '--repeat', '3'] + opts(name, 8))
        print(name, 'full build: loop cycles %.0f in sessions %.0f, mean sessions %.2f, lane efficiency %.3f' % (j['loop_cycles_mean'], j['session_cycles_mean'], j['mean_sessions'], j['lane_efficiency']), flush=True)
        f = pts_file(name)
        ms = []
        for i in range(3):
            idle()
            p = subprocess.run(['timeout', '-k', '2', '30'] + rtnn_cmd(name, f), cwd=os.path.dirname(RTNN), env=rtnn_env(), capture_output=True, text=True)
            open('%s/rtnn_%s_%s.log' % (RAW, name, stamp()), 'x').write(p.stdout + p.stderr)
            m = re.search(r'time search compute: ([0-9.eE+-]+) ms', p.stdout + p.stderr)
            if p.returncode or not m: sys.exit('STOP rtnn %s' % (p.stdout + p.stderr)[-2000:])
            ms.append(float(m[1]))
        print(name, 'RTNN search compute ms', ms, flush=True)


def ncu_():
    for name in INPUTS:
        f = pts_file(name)
        for g, m in GROUPS.items():
            out = '%s/ncu_ours_%s_%s_%s.csv' % (RAW, name, g, stamp())
            ours(TOP + '/k_time_s1', 'ncu_ours_%s_%s' % (name, g), ['--mode', 'real', '--stats-only', '--repeat', '1', '--ncu', ','.join(m), '--ncu-out', out] + opts(name, 8))
            out = '%s/ncu_optix_%s_%s_%s.csv' % (RAW, name, g, stamp())
            n, r, seed = INPUTS[name]
            ours(TOP + '/k_time_s0', 'ncu_optix_%s_%s' % (name, g), ['--mode', 'real', '--stats-only', '--optix-only', '--ncu', ','.join(m), '--ncu-out', out, '--ncu-kernel', 'regex:optixLaunch'] + opts(name, 8))
            out = '%s/ncu_rtnn_%s_%s_%s.csv' % (RAW, name, g, stamp())
            idle()
            p = subprocess.run(['timeout', '-k', '2', '30', CUDA + '/bin/ncu', '--cache-control', 'none', '--clock-control', 'none', '--kernel-name', 'regex:optixLaunch', '--metrics', ','.join(m), '--csv', '--page', 'raw', '--log-file', out] + rtnn_cmd(name, f),
                               cwd=os.path.dirname(RTNN), env=dict(rtnn_env(), TMPDIR=os.path.expanduser('~/ncutmp')), capture_output=True, text=True)
            if p.returncode: sys.exit('STOP ncu rtnn %s' % (p.stdout + p.stderr)[-2000:])
            print(name, g, 'ok', flush=True)


def table(path):
    t = open(path).read()
    r = list(csv.reader(io.StringIO(t[t.index('"ID"'):])))
    h = r[0]
    return [dict(zip(h, x)) for x in r[2:] if x and x[0].isdigit()]


def report():
    for name in INPUTS:
        n = INPUTS[name][0]
        for g, ms in GROUPS.items():
            print('== %s %s' % (name, g))
            got = {}
            for who in ('ours', 'optix', 'rtnn'):
                rows = table(sorted(glob.glob('%s/ncu_%s_%s_%s_2*.csv' % (RAW, who, name, g)))[-1])
                # the search launch: the row with the most of the first metric (several launches: RTNN, and the harness check launch)
                key = ms[0]
                best = max(rows, key=lambda x: float(x[key].replace(',', '') or 0))
                got[who] = (best, len(rows))
            print('%-60s %14s %14s %14s' % ('metric (rows: %s)' % ', '.join('%s %d' % (k, v[1]) for k, v in got.items()), 'ours', 'OptiX', 'RTNN'))
            for m in ms:
                v = [float(got[w][0][m].replace(',', '')) for w in ('ours', 'optix', 'rtnn')]
                if g != 'stall' and m.endswith('.sum') and not m.startswith('gpu__'):
                    v = [x / n for x in v]
                    label = m.replace('.sum', ' per query')
                else:
                    label = m.replace('smsp__average_warps_issue_stalled_', 'stalled ').replace('_per_issue_active.ratio', '')
                print('%-60s %14.2f %14.2f %14.2f' % (label, *v))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True); os.makedirs(os.path.expanduser('~/ncutmp'), exist_ok=True)
    {'build': build, 's0': s0, 'time': time_, 'ncu': ncu_, 'report': report}[sys.argv[1]]()

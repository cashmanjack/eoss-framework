"""Rescheduled inner loop (predictions: model/predictions_sched4.md): build_rtnn.py --fix 3 [--sched]. GPU 1. Raw on local scratch.
Inputs: uniform 262,144 (queries = points, seed 12), Porto 1M with its first 65,536 points as queries in file (trajectory) and Morton order (files of ttu/bench/Occ_1).

    run.py build | s0 | check | time | rtnn"""
import importlib.util, json, os, re, statistics as st, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sp = importlib.util.spec_from_file_location('occ', os.path.join(HERE, '..', 'Occ_1', 'run.py')); O = importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
O.RAW = RAW = '/local/scratch/a/cashman3/raw/step1'
TOP = O.TOP
VARIANTS = {'base': ['--timing', '--fix', '3'], 'sched': ['--timing', '--fix', '3', '--sched']}
if os.environ.get('STEP') == '2':   # step 2 against step 1
    VARIANTS = {'sched': ['--timing', '--fix', '3', '--sched'], 'quad': ['--timing', '--fix', '3', '--sched', '--quad']}
A_, B_ = list(VARIANTS)
H = ['--recpts', '--compact']
HV = lambda v: H + (['--quad'] if v.startswith('quad') else [])
RTNN = os.path.expanduser('~/thirdparty/div1/rtnn/src/build/bin/optixNSearch')
C1 = lambda r, w, b, q=True: ['--pts', '4096', '--r', str(r), '--seed', '7', '--warps', str(w), '--blocks', str(b)] + (['--qpts'] if q else [])
SMALL = {'one': C1(0.08, 1, 1), 'miss': C1(0.0005, 8, 16, False), 'c1': C1(0.08, 8, 16), 'cap': C1(0.3, 8, 16)}   # cap: more than 64 neighbours per query


def big(extra=()):
    return ['--pts', '262144', '--r', '0.021', '--seed', '12', '--qpts', '--warps', '8', '--blocks', '1024'] + list(extra)


def full(name):
    return big(['--nocpu'] if False else []) if name == 'uniform' else O.opts('porto_' + name.split('_')[1])


INPUTS = ('uniform', 'porto_traj', 'porto_morton')


def binp(v, stage):
    return '%s/%s_s%d' % (TOP, v, stage)


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + O.RE, '-o', TOP + '/rtnn_host', O.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=O.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', TOP + '/rtnn_dev.ptx', O.RE + '/rtnn_dev.cu'], check=True, env=O.ENV, capture_output=True)
    t = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); T = importlib.util.module_from_spec(t); t.loader.exec_module(T)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for name, stage, rounds, fl in [(v, s, 1 if s == 0 else 1000, VARIANTS[v]) for v in VARIANTS for s in (0, 1)] + [(v + 'r5', 0, 5, VARIANTS[v]) for v in VARIANTS]:
        out = binp(name, stage)
        p = subprocess.run([O.VENV, O.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', out, '--rounds', str(rounds)] + fl, capture_output=True, text=True, env=O.ENV)
        if p.returncode: sys.exit(p.stdout + p.stderr)
        c = subprocess.run([O.VENV, O.S3 + '/check_seq.py', out], capture_output=True, text=True, env=O.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print(name, 'stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def s0():
    """Stage 0 (no TTU): injected answers with run counts up to 63; five rounds; large radius so that more than 64 neighbours occur (the store cap)."""
    for v in VARIANTS:
        for name, args in SMALL.items():
            O.invoke(binp(v, 0), 's0_%s_%s' % (v, name), ['--mode', 'inject', '--stats-only'] + HV(v) + args)
            O.invoke(binp(v + 'r5', 0), 's0r5_%s_%s' % (v, name), ['--mode', 'inject', '--inject-rounds', '5', '--stats-only'] + HV(v) + args)
        for r in ('0.5', '0.9'):
            O.invoke(binp(v + 'r5', 0), 's0r5cap_%s_%s' % (v, r), ['--mode', 'inject', '--inject-rounds', '5', '--stats-only'] + HV(v) + C1(r, 8, 16))
        for inp in INPUTS:
            O.invoke(binp(v, 0), 's0_%s_%s' % (v, inp), ['--mode', 'inject', '--stats-only'] + HV(v) + full(inp))
        print('stage 0', v, 'ok', flush=True)


def check():
    for name, args in list(SMALL.items()) + [(i, None) for i in INPUTS]:
        got = {}
        for v in VARIANTS:
            j = O.invoke(binp(v, 1), 'chk_%s_%s' % (v, name), ['--mode', 'real', '--stats-only'] + HV(v) + (args if args is not None else full(name)))
            if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu']: sys.exit('STOP wrong %s %s %s' % (v, name, j))
            got[v] = j
        a, b = got[A_], got[B_]
        diff = [k for k in ('checked', 'mean_sessions', 'sessions_max', 'lane_efficiency', 'mean_neighbours', 'capped_queries') if a[k] != b[k]]
        print('%-13s checked %d, exact (bad 0), neighbours %.2f, capped %d, sessions %.2f; %s differs from %s in: %s' % (name, b['checked'], b['mean_neighbours'], b['capped_queries'], b['mean_sessions'], B_, A_, diff or 'nothing'), flush=True)
        if diff: sys.exit('STOP')


def timing():
    for rep in range(3):
        for inp in INPUTS:
            for v in VARIANTS:
                j = O.invoke(binp(v, 1), 'time_%s_%s_r%d' % (v, inp, rep), ['--mode', 'real', '--stats-only', '--repeat', '7', '--optix-repeat', '11'] + HV(v) + full(inp))
                if j['bad_ours_vs_optix']: sys.exit('STOP')
                print('TIME', inp, v, rep, round(st.median(j['ttu_ms'][1:]), 5), 'harness_optix', round(st.median(j['optix_ms'][1:]), 5), flush=True)


def rtnn():
    sys.path.insert(0, os.path.join(ROOT, 'model', 'blind_tools')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Base_1'))
    os.environ['BASE_GPU'] = '1'
    import blind_common as bc, base_common as B
    import numpy as np
    B.WARM_BIN = TOP + '/warm'
    if not os.path.exists(B.WARM_BIN):
        subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', B.WARM_BIN, os.path.join(ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    u = TOP + '/pts_uni262k.csv'
    if not os.path.exists(u):
        O.invoke(binp(A_, 0), 'dumpbig', ['--mode', 'real', '--stats-only', '--optix-only'] + big(['--dump-pts', u]))
    info = O.info()
    sets = {'uniform': (u, u, '0.021'), 'porto_traj': (info['porto']['pts'], TOP + '/q_porto_traj.csv', repr(info['porto']['r'])), 'porto_morton': (info['porto']['pts'], TOP + '/q_porto_morton.csv', repr(info['porto']['r']))}
    env = B.env(extra={'RTNN_DRAM_GB': '11.5958'})
    out = {}
    for name, (pts, q, r) in sets.items():
        base = [RTNN, '-f', pts, '-q', q, '-r', r, '-k', '50', '-p', '0', '-s', '0', '-m', '0', '-d', '0']
        load = lambda f: np.loadtxt(f, delimiter=',', dtype=np.float64).astype(np.float32)
        B.idle_check()
        print(name, 'load check', bc.load_check(base, os.path.dirname(RTNN), env, load(pts), load(q)), flush=True)
        for label, flags in (('sorted by RTNN', []), ('order kept', ['-qs', '0', '-ps', '0'])):
            runs = []
            for i in range(5):
                x = bc.run_full(B, base + flags, os.path.dirname(RTNN), env, 300)
                txt = x.pop('stdout') + x['stderr']
                m = re.search(r'time search compute: ([0-9.eE+-]+) ms', txt); k = re.search(r'KERNEL queries \d+ ms ([0-9.]+)', txt)
                if x['rc'] or not m: sys.exit('STOP rtnn %s' % txt[-2000:])
                runs.append(dict(search_ms=float(m[1]), kernel_ms=float(k[1]) if k else None, full_clock=x['clock']['full_clock']))
            used = [y for y in runs if y['full_clock']]
            out['%s | %s' % (name, label)] = runs
            print('RTNN %-13s %-15s search compute median %.4f ms, launch event %s ms (%d of %d runs at full clock)' % (name, label, st.median([y['search_ms'] for y in used]), '%.4f' % st.median([y['kernel_ms'] for y in used]) if used and used[0]['kernel_ms'] else '-', len(used), len(runs)), flush=True)
    json.dump(out, open('%s/rtnn_%s.json' % (RAW, O.stamp()), 'x'))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'build': build, 's0': s0, 'check': check, 'time': timing, 'rtnn': rtnn}[sys.argv[1]]()

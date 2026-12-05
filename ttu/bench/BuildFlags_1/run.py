"""OptiX build flags and our radius search (predictions: model/predictions_leafslot_buildflags.md). RTX 4090, GPU 1.
Six trees per input: build flags none, prefer fast trace, prefer fast build, each without and with compaction (rtnn_host RTNN_BUILD_FLAGS). Inputs: F551's uniform 262,144 and Porto 1M
(65,536 queries), plus uniform 1M points with 262,144 of them as queries (r 0.0134, about the same neighbors per query). Kernel: F551's pick (uniform one candidate, Porto four).
Points and radii are copied from the Gap_1 data directory (/dev/shm/rgap, Adapt_1 data).

    run.py data | build | gate | variants | trees | time      (stop at the first fault, hang or wrong result)"""
import importlib.util, json, os, shutil, statistics as st, struct, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('adapt', os.path.join(HERE, '..', 'Adapt_1', 'run.py')); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
O, stagegate = A.O, A.stagegate
TOP = '/dev/shm/bflags'; SRC = '/dev/shm/rgap'
RAW = os.path.expanduser('~/eoss/notes/tethys/buildflags')
A.TOP = O.TOP = TOP; A.RAW = O.RAW = RAW
FLAGS = {'none': 0, 'none+compact': 2, 'fast_trace': 4, 'fast_trace+compact': 6, 'fast_build': 8, 'fast_build+compact': 10}
SETS = ('uniform', 'porto', 'uniform1m')
R1M = 0.0134


def binname(n):
    return {'uniform': 'sched', 'porto': 'quad_c512', 'uniform1m': 'sched'}[n]


def hopts(n):
    return A.hopts('quad', 512) if n == 'porto' else A.hopts('sched', 64)


def args(n):
    if n == 'uniform':
        return A.args(n, 'file')
    if n == 'porto':
        return A.args(n, 'file')
    return ['--load-pts', TOP + '/pts_uniform1m.csv', '--load-q', TOP + '/q_uniform1m.csv', '--r', repr(float(np.float32(R1M))), '--warps', '8', '--blocks', '1024', '--nocpu']


def setflags(name):
    O.ENV['RTNN_BUILD_FLAGS'] = str(FLAGS[name])


def data():
    os.makedirs(TOP)
    inf = json.load(open(SRC + '/info.json'))
    for f in ('pts_uniform.csv', 'pts_porto.csv', 'q_porto_file.csv'):
        shutil.copy(SRC + '/' + f, TOP)
    for n in ('uniform', 'porto'):
        inf[n]['pts'] = TOP + '/pts_%s.csv' % n
    P = np.random.default_rng(11).random((1000000, 3)).astype(np.float32)
    np.savetxt(TOP + '/pts_uniform1m.csv', P, fmt='%.9g', delimiter=',')
    np.savetxt(TOP + '/q_uniform1m.csv', P[:262144], fmt='%.9g', delimiter=',')
    json.dump(inf, open(TOP + '/info.json', 'x'))
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + O.RE, '-o', TOP + '/rtnn_host', O.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=O.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', TOP + '/rtnn_dev.ptx', O.RE + '/rtnn_dev.cu'], check=True, env=O.ENV, capture_output=True)
    shutil.copy(SRC + '/words.txt', TOP) if os.path.exists(SRC + '/words.txt') else None
    if not os.path.exists(TOP + '/words.txt'):
        t = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); T = importlib.util.module_from_spec(t); t.loader.exec_module(T)
        open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')


def build():
    for name, variant, cap in (('sched', 'sched', 64), ('quad', 'quad', 64), ('quad_c512', 'quad', 512)):
        A.build_one(name + '_s0', variant, cap, 0, 1)
        A.build_one(name + 'r5_s0', variant, cap, 0, 5)
        A.build_one(name + '_s1', variant, cap, 1, 1000)


def gate():
    for name, variant, cap in (('sched', 'sched', 64), ('quad', 'quad', 64), ('quad_c512', 'quad', 512)):
        h = ['--mode', 'inject', '--stats-only'] + A.hopts(variant, cap)
        s0, r5 = A.binp(name, 0), '%s/%sr5_s0' % (TOP, name)
        cases = []
        if cap == 64:
            for k, a in A.SMALL.items():
                cases += [(s0, [RAW, 's0_%s_%s' % (name, k)] + h + a), (r5, [RAW, 's0r5_%s_%s' % (name, k), '--inject-rounds', '5'] + h + a)]
        else:
            cases.append((r5, [RAW, 's0r5cap_%s' % name, '--inject-rounds', '5'] + h + A.C1(0.9, 8, 16)))
        cases += [(s0, [RAW, 's0_%s_%s' % (name, n)] + h + args(n)) for n in SETS if binname(n) == name]
        k = stagegate.suite(A.binp(name, 1), cases, A.WRAP, env=O.ENV)
        print('stage 0', name, 'passed: %d cases' % k, flush=True)


def invoke(binary, label, extra):
    j = O.invoke(A.binp(binary, 1), label, extra)
    if j['bad_ours_vs_optix'] or j['unfinished'] or j['capped_queries'] and 'cap' not in label or j.get('bad_ours_vs_cpu') and '--nocpu' not in extra:
        sys.exit('STOP wrong %s %s' % (label, {k: j.get(k) for k in ('bad_ours_vs_optix', 'bad_ours_vs_cpu', 'unfinished', 'capped_queries')}))
    return j


def variants():
    """Each tree: one warp hit and a miss input, ours against OptiX and the CPU on the same tree."""
    for name in FLAGS:
        setflags(name)
        for binary, variant in (('sched', 'sched'), ('quad', 'quad')):
            for case in ('one', 'miss'):
                j = invoke(binary, 'v_%s_%s_%s' % (name, binary, case), ['--mode', 'real', '--stats-only'] + A.hopts(variant, 64) + A.SMALL[case])
                print('%-20s %-6s %-4s ok: mean neighbours %.2f, sessions %.2f' % (name, binary, case, j['mean_neighbours'], j['mean_sessions']), flush=True)


def stats(gas):
    d = open(gas, 'rb').read()
    root, = struct.unpack_from('<Q', d, 0x20); nn, = struct.unpack_from('<I', d, 0x58)
    todo, depth, kids, leaf, prims, ld = [root], [1], 0, 0, 0, []
    i = 0
    while i < len(todo):
        o = todo[i]; rel, = struct.unpack_from('<i', d, o + 0x1c); k = 0
        for s in range(12):
            e = d[o + 0x20 + 8 * s: o + 0x28 + 8 * s]
            if e[4] == 0xff and e[5] == 0 and e[6] == 0 and e[7] == 0:
                continue
            kids += 1
            if e[7] == 0:
                todo.append(o + 128 * (rel + k)); depth.append(depth[i] + 1); k += 1
            else:
                leaf += 1; prims += e[7] & 0x3f; ld.append(depth[i])
        i += 1
    assert len(todo) == nn
    return dict(nodes=nn, depth_max=max(depth), leaf_depth_mean=float(np.mean(ld)), children=kids / nn, leaf_slots=leaf, prims=prims, prims_per_slot=prims / leaf)


def queries(n):
    i = json.load(open(TOP + '/info.json'))
    f = {'uniform': i['uniform']['pts'], 'porto': TOP + '/q_porto_file.csv', 'uniform1m': TOP + '/q_uniform1m.csv'}[n]
    first = open(f).readline()
    return np.loadtxt(f, delimiter=',' if ',' in first else None, dtype=np.float64).astype('<f4')


def trees():
    subprocess.run(['g++', '-O2', '-fopenmp', '-o', TOP + '/walk', A.ROOT + '/model/v3/walk.cpp'], check=True)
    out = {}
    for n in SETS:
        Q = queries(n); Q[np.linspace(0, len(Q) - 1, 20000).astype(int)].tofile(TOP + '/wq.f32')
        for name in FLAGS:
            setflags(name)
            gas = '%s/gas.bin' % TOP
            j = O.invoke(A.binp(binname(n), 0), 'gas_%s_%s' % (n, name), ['--mode', 'real', '--stats-only', '--optix-only', '--dump-gas', gas] + hopts(n) + args(n))
            s = stats(gas); s['bytes'] = j['gas_size']
            w = subprocess.run([TOP + '/walk', gas, TOP + '/wq.f32'], capture_output=True, text=True, check=True).stdout.split('\n')
            c = np.array([l.split() for l in w[1:] if l], np.int64).mean(0)
            s.update(q_nodes=float(c[0]), q_slots=float(c[1]), q_prims=float(c[2])); os.remove(gas)
            out['%s %s' % (n, name)] = s
            print(n, name, json.dumps(s), flush=True)
    json.dump(out, open('%s/trees_%s.json' % (RAW, O.stamp()), 'x'), indent=1)


def timing():
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = {}
    names = list(FLAGS)
    for rep in range(3):
        for n in SETS:
            for name in (names if rep % 2 == 0 else names[::-1]):
                setflags(name)
                subprocess.run([TOP + '/warm', '2000'], env=dict(O.ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1'), check=True, capture_output=True, timeout=30)
                j = invoke(binname(n), 'time_%s_%s_r%d' % (n, name, rep), ['--mode', 'real', '--stats-only', '--repeat', '9', '--optix-repeat', '11', '--prelaunch'] + hopts(n) + args(n))
                t, x = st.median(j['ttu_ms'][1:]), st.median(j['optix_ms'][1:])
                out.setdefault('%s %s' % (n, name), []).append(dict(ttu_ms=t, optix_ms=x, queries=j['queries'], neighbours=j['mean_neighbours'], sessions=j['mean_sessions'], checked=j['checked']))
                print('TIME %-9s %-20s rep %d ours %.4f ms optix %.4f ms (checked %d, all equal to OptiX)' % (n, name, rep, t, x, j['checked']), flush=True)
    json.dump(out, open('%s/time_%s.json' % (RAW, O.stamp()), 'x'), indent=1)
    for k, v in out.items():
        a = [y['ttu_ms'] for y in v]; q = v[0]['queries']
        print('%-32s ours %.4f ms (%.4f to %.4f) %.3f ns/ray | OptiX %.4f ms %.3f ns/ray | neighbours %.2f sessions %.2f' % (k, st.median(a), min(a), max(a), st.median(a) / q * 1e6,
              st.median([y['optix_ms'] for y in v]), st.median([y['optix_ms'] for y in v]) / q * 1e6, v[0]['neighbours'], v[0]['sessions']))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'build': build, 'gate': gate, 'variants': variants, 'trees': trees, 'time': timing}[sys.argv[1]]()

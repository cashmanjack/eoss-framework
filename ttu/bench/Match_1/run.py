"""Matched launch protocol: first launch and warm median for our kernel, our OptiX program (neighbor count in payload) and RTNN (predictions: model/predictions_clean.md D).
GPU 1. Raw on local scratch. Data, builds and the stage gate reuse Adapt_1; every run starts after a 2 s warm up process.

    /usr/bin/python3 run.py data | order | build | gate | one | time | rtnn | report
"""
import glob, importlib.util, json, os, re, statistics as st, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('adapt', os.path.join(HERE, '..', 'Adapt_1', 'run.py')); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
O = A.O
A.TOP = O.TOP = TOP = '/dev/shm/match'; A.RAW = O.RAW = RAW = '/local/scratch/a/cashman3/raw/match'
A.RTNN = sorted(glob.glob(os.path.expanduser('~/thirdparty/blind/rtnn_clean_*/k50/bin/optixNSearch')))[-1]   # query order dump: the clean build
MATCH = sorted(glob.glob('/local/scratch/a/cashman3/thirdparty/pw/rebuild/rtnn_rt_match_*/bin/optixNSearch'))[-1]
CONDS = {'asis': [], 'spin': ['--prewarm', '50'], 'spinpre': ['--prewarm', '50', '--prelaunch']}
REPS = 5


def used():
    """The build each input runs: the selected variant with every neighbor stored."""
    return {n: A.build_name(i['pick']['build'], n) for n, i in A.info().items()}


_all, _cases = A.builds, A.cases
A.builds = lambda: {k: v for k, v in _all().items() if k in used().values()}


def cases(name):
    variant, cap = A.builds()[name]
    h = ['--mode', 'inject', '--stats-only'] + A.hopts(variant, cap)
    extra = [(A.binp(name, 0), [RAW, 's0match_%s_%s_%s_%s' % (name, n, o, c)] + h + CONDS[c] + A.args(n, o)) for n, b in used().items() if b == name for o in A.ORDERS for c in ('spin', 'spinpre')]
    return _cases(name) + extra


A.cases = cases


def data():
    A.data()
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', '-I' + os.path.expanduser('~/optix_sdk/include'), '-I' + O.RE, '-o', TOP + '/rtnn_dev_pay.ptx', O.RE + '/rtnn_dev.cu', '-DNOCOUNT', '-DPAYCOUNT'], check=True, env=O.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)


def warm():
    w = subprocess.run([TOP + '/warm', '2000'], env=dict(O.ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1'), capture_output=True, text=True, timeout=30)
    if w.returncode: sys.exit('warm failed ' + w.stderr[-300:])


def opts(n):
    v = A.info()[n]['pick']['build']
    return used()[n], A.hopts(v, A.caps()[n])


def one():
    """Smallest launch first: one warp of each stage 1 build, with the new host switches."""
    for name, (variant, cap) in A.builds().items():
        j = O.invoke(A.binp(name, 1), 'one_%s' % name, ['--mode', 'real', '--stats-only'] + CONDS['spinpre'] + A.hopts(variant, cap) + A.SMALL['one'])
        if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['unfinished']: sys.exit('STOP wrong %s %s' % (name, j))
        print('one warp', name, 'exact', flush=True)


def check(j, what):
    if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['capped_queries'] or j['unfinished']: sys.exit('STOP wrong %s' % what)


def timing():
    for rep in range(REPS):
        for n in A.SETS:
            for o in A.ORDERS:
                for c, extra in CONDS.items():
                    name, h = opts(n)
                    warm()
                    j = O.invoke(A.binp(name, 1), 'm_%s_%s_%s_r%d' % (c, n, o, rep), ['--mode', 'real', '--stats-only', '--repeat', '9', '--optix-repeat', '9', '--ptx', 'rtnn_dev_pay.ptx'] + extra + h + A.args(n, o))
                    check(j, (n, o, c))
                    print('M %-8s %-5s %-7s %d ours first %.4f warm %.4f (%4.0f MHz) | optix first %.4f warm %.4f (%4.0f MHz)' % (n, o, c, rep, j['ttu_ms'][0], st.median(j['ttu_ms'][1:]), j['mhz_before_ttu_first'], j['optix_first_ms'], st.median(j['optix_ms']), j['mhz_before_optix_first']), flush=True)


def rtnn():
    bc, B, env = A.rtnn_env()
    B.WARM_BIN = TOP + '/warm'
    out = {}
    cr = {}
    for rep in range(REPS):
        for n in A.SETS:
            k = max(A.info()[n]['max'] + 16, 64)
            A.RTNN = MATCH
            base = A.rtnn_cmd(n, A.qfile(n), k)
            if n not in cr:
                txt = bc.run_full(B, base, os.path.dirname(MATCH), env, 300)
                cr[n] = re.search(r'Calculated cellRadiusRatio: ([0-9.]+)', txt['stdout'] + txt['stderr'])[1]
            for o, flags in (('file', ['-qs', '0', '-ps', '0']), ('rsort', ['-ac', '0', '-cr', cr[n]])):
                for c in ('asis', 'spin'):
                    e = dict(env, RTNN_REPEAT='9')
                    if c == 'spin': e['RTNN_PREWARM'] = '50'
                    B.idle_check()
                    x = B.run(base + flags, os.path.dirname(MATCH), e, 300)
                    t = x['stdout'] + x['stderr']
                    r = [(float(m[0]), int(m[1]), float(m[2])) for m in re.findall(r'KERNEL queries \d+ ms ([0-9.]+) rep (\d+) mhz ([0-9]+)', t)]
                    if x['rc'] or len(r) != 9: sys.exit('STOP rtnn %s' % t[-2000:])
                    rec = dict(first=r[0][0], warm=st.median(v[0] for v in r[1:]), mhz=r[0][2], all=[v[0] for v in r])
                    out.setdefault('%s|%s|%s' % (n, o, c), []).append(rec)
                    print('R %-8s %-5s %-4s %d first %.4f warm %.4f (%4.0f MHz)' % (n, o, c, rep, rec['first'], rec['warm'], rec['mhz']), flush=True)
    json.dump(dict(cr=cr, runs=out, binary=MATCH), open('%s/rtnn_%s.json' % (RAW, O.stamp()), 'x'))


def report():
    rt = json.load(open(sorted(glob.glob(RAW + '/rtnn_2*.json'))[-1]))['runs']
    ours = {}
    for n in A.SETS:
        for o in A.ORDERS:
            for c in CONDS:
                files = [f for rep in range(REPS) for f in glob.glob('%s/m_%s_%s_%s_r%d_2*.json' % (RAW, c, n, o, rep))]
                assert len(files) == REPS, (n, o, c, len(files))
                J = [json.load(open(f)) for f in files]
                ours[(n, o, c)] = dict(first=st.median(j['ttu_ms'][0] for j in J), warm=st.median(st.median(j['ttu_ms'][1:]) for j in J), mhz=st.median(j['mhz_before_ttu_first'] for j in J),
                                       ofirst=st.median(j['optix_first_ms'] for j in J), owarm=st.median(st.median(j['optix_ms']) for j in J), omhz=st.median(j['mhz_before_optix_first'] for j in J))
    m = lambda k, key: st.median(v[key] for v in rt[k])
    print('| input, order | condition | ours first / warm ms (ratio, MHz) | our OptiX first / warm (ratio, MHz) | RTNN first / warm (ratio, MHz) | RTNN/ours first | RTNN/ours warm |')
    print('|---|---|---|---|---|---|---|')
    for n in A.SETS:
        for o in A.ORDERS:
            for c in CONDS:
                u = ours[(n, o, c)]; k = '%s|%s|%s' % (n, o, 'asis' if c == 'asis' else 'spin')
                rtxt = '%.3f / %.3f (%.2f, %.0f)' % (m(k, 'first'), m(k, 'warm'), m(k, 'first') / m(k, 'warm'), m(k, 'mhz')) if c != 'spinpre' else '-'
                lead = '%.2f | %.2f' % (m(k, 'first') / u['first'], m(k, 'warm') / u['warm']) if c != 'spinpre' else '- | -'
                print('| %s, %s | %s | %.3f / %.3f (%.2f, %.0f) | %.3f / %.3f (%.2f, %.0f) | %s | %s |' % (n, o, c, u['first'], u['warm'], u['first'] / u['warm'], u['mhz'], u['ofirst'], u['owarm'], u['ofirst'] / u['owarm'], u['omhz'], rtxt, lead))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'order': A.order, 'build': A.build, 'gate': A.gate, 'one': one, 'time': timing, 'rtnn': rtnn, 'report': report}[sys.argv[1]]()

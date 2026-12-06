"""Energy_2 part B (predictions: model/predictions_energy2.md): clock, power and energy per query of our radius search (rehosted kernel, launch repeated for S seconds) and of our exact
growing radius kNN (whole searches repeated), on RTX 6000 Ada, GPU 1. Uses Occ_1 (radius search inputs and builds) and Knn_3 (kNN inputs, builds, gate) unchanged, the host's new --sustain option
and per rep t0/t1 in the e2e json. NVML sampler every 10 ms (sampler.py). Stage gate before stage 1, smallest launch first, hit and miss, every answer exact (CPU truth for kNN). 

    partb.py kdata | kbuild | kgate | kfirst | krun REPS | rdata | rbuild | rgate | rfirst | rrun SECONDS"""
import importlib.util, json, os, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sampler


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


def knn():
    K3 = load('k3', os.path.join(HERE, '..', 'Knn_3', 'run.py')); K3.CAPS = (64,); return K3


def kdata():
    K3 = knn(); K3.K1.SETS = K3.SETS; K3.K1.data()


def kbuild(): knn().build()
def kgate(): knn().gate()
def kfirst(): knn().first()


def summarize(S, t0, t1, n_units, unit, label):
    e = S.energy(t0, t1); c, p, u = S.window(t0, t1)
    print('%s: window %.2f s, %d %s; NVML energy %.1f J -> %.0f W; mean instantaneous power %.0f W; SM clock median %d MHz (%d to %d); gross %.3g uJ per query' % (
        label, t1 - t0, n_units, unit, (e or 0) / 1000, (e or 0) / 1000 / (t1 - t0), st.mean(p), st.median(c), min(c), max(c), 0), flush=True)
    return e, c, p


def krun(reps):
    K3 = knn(); out = {}
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', K3.TOP + '/warm', os.path.join(K3.A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=K3.O.ENV, capture_output=True)
    for n, s in K3.SETS.items():
        idle = sampler.idle(4.0); K3.warm()
        with sampler.Sampler() as S:
            j, ids, d = K3.ours(n, {'uniform': 1000, 'porto': 400}[n] if reps == 'auto' else int(reps), [], 'sust_%s' % n)
            R = j['reps']
        w = K3.wrong(n, ids, d)
        if w or max(x['left_active'] for x in R): sys.exit('STOP: %d wrong lists for %s' % (w, n))
        k = len(R) // 4; keep = R[k:]; t0, t1 = keep[0]['t0'], keep[-1]['t1']
        e = S.energy(t0, t1); c, p, u = S.window(t0, t1); nq = s_q = K3.SETS[n]['q']
        tot = [x['total'] for x in keep]; per_search = (t1 - t0) / len(keep)
        row = dict(input=n, queries=nq, searches=len(keep), window_s=t1 - t0, search_ms_loop=per_search * 1000, search_ms_median=st.median(tot), nvml_J=(e or 0) / 1000, nvml_W=(e or 0) / 1000 / (t1 - t0), mean_power_W=st.mean(p), clock_median=st.median(c), clock_min=min(c), clock_max=max(c), util_mean=st.mean(u),
                   idle_W=idle, gross_uJ_per_query=(e or 0) * 1e3 / (len(keep) * nq), net_uJ_per_query=((e or 0) / 1000 - idle * (t1 - t0)) * 1e6 / (len(keep) * nq), wrong=w)
        out[n] = row; print(json.dumps(row), flush=True)
    json.dump(out, open('%s/sust_knn_%s.json' % (K3.RAW, K3.O.stamp()), 'x'), indent=1)


# ---------------------------------------------------------------- radius search (Occ_1)
def occ():
    O1 = load('occ1', os.path.join(HERE, '..', 'Occ_1', 'run.py'))
    O1.TOP = '/dev/shm/occ'; O1.RAW = '/local/scratch/a/cashman3/raw/occ'; O1.BUILDS = {'t3': O1.BUILDS['t3']}; O1.INPUTS = ('uni_file', 'porto_traj'); os.makedirs(O1.RAW, exist_ok=True)
    return O1


def rdata(): occ().data()


def rbuild():
    O1 = occ(); b = O1.subprocess.run
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    os.makedirs(O1.TOP, exist_ok=True)
    O1.subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + O1.RE, '-o', O1.TOP + '/rtnn_host', O1.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=O1.ENV, capture_output=True)
    O1.subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O1.RE, '-o', O1.TOP + '/rtnn_dev.ptx', O1.RE + '/rtnn_dev.cu'], check=True, env=O1.ENV, capture_output=True)
    T = load('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py'))
    open(O1.TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    flags = O1.BUILDS['t3'][0]
    for stage in (0, 1):
        out = '%s/t3_s%d' % (O1.TOP, stage)
        p = O1.subprocess.run([O1.VENV, O1.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', O1.TOP + '/rtnn_host', '--out', out, '--rounds', '1' if stage == 0 else '1000'] + flags, capture_output=True, text=True, env=O1.ENV)
        if p.returncode: sys.exit(p.stdout + p.stderr)
        c = O1.subprocess.run([O1.VENV, O1.S3 + '/check_seq.py', out], capture_output=True, text=True, env=O1.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('t3 stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def rgate():
    O1 = occ(); sys.path.insert(0, os.path.join(O1.ROOT, 'ttu', 'config')); import stagegate
    h = O1.BUILDS['t3'][1]; s0 = O1.TOP + '/t3_s0'; cases = []
    for inp in O1.INPUTS:
        for size in ('w', 'q'):
            kw = dict(warps=1, blocks=1, qfile='%s/w_%s.csv' % (O1.TOP, inp)) if size == 'w' else {}
            cases.append((s0, [O1.RAW, 's0_t3_%s_%s' % (size, inp), '--mode', 'inject', '--stats-only'] + h + O1.opts(inp, **kw)))
    k = stagegate.suite(O1.TOP + '/t3_s1', cases, O1.RE + '/rtnn_run.py', env=O1.ENV)
    print('stage 0 passed: %d cases, marker %s' % (k, stagegate.sha(O1.TOP + '/t3_s1')[:16]), flush=True)


def rfirst():
    O1 = occ(); h = O1.BUILDS['t3'][1]
    for inp in O1.INPUTS:
        for size in ('w', 'q'):
            kw = dict(warps=1, blocks=1, qfile='%s/w_%s.csv' % (O1.TOP, inp)) if size == 'w' else {}
            a = O1.invoke(O1.TOP + '/t3_s1', 'first_%s_%s' % (size, inp), ['--mode', 'real', '--stats-only'] + h + O1.opts(inp, **kw))
            print('%s %s exact vs OptiX (bad %d); neighbours %.1f, sessions mean %.1f' % (size, inp, a['bad_ours_vs_optix'], a['mean_neighbours'], a['mean_sessions']), flush=True)
            if a['bad_ours_vs_optix']: sys.exit('STOP')


def rrun(sec):
    O1 = occ(); h = O1.BUILDS['t3'][1]; out = {}
    for inp in O1.INPUTS:
        idle = sampler.idle(4.0)
        with sampler.Sampler() as S:
            j = O1.invoke(O1.TOP + '/t3_s1', 'sust_%s' % inp, ['--mode', 'real', '--stats-only', '--repeat', '5', '--sustain', str(sec)] + h + O1.opts(inp))
        if j['bad_ours_vs_optix']: sys.exit('STOP: %d wrong' % j['bad_ours_vs_optix'])
        t0, t1, n = j['sustain_t0'], j['sustain_t1'], j['sustain_launches']; e = S.energy(t0, t1); c, p, u = S.window(t0, t1); nq = O1.NQ
        row = dict(input=inp, queries=nq, launches=n, window_s=t1 - t0, launch_ms_loop=(t1 - t0) / n * 1000, launch_ms_median=st.median(j['ttu_ms'][1:]), nvml_J=(e or 0) / 1000, nvml_W=(e or 0) / 1000 / (t1 - t0), mean_power_W=st.mean(p), clock_median=st.median(c), clock_min=min(c), clock_max=max(c), util_mean=st.mean(u),
                   idle_W=idle, gross_uJ_per_query=(e or 0) * 1e3 / (n * nq), net_uJ_per_query=((e or 0) / 1000 - idle * (t1 - t0)) * 1e6 / (n * nq), bad=j['bad_ours_vs_optix'], neighbours=j['mean_neighbours'])
        out[inp] = row; print(json.dumps(row), flush=True)
    json.dump(out, open('%s/sust_radius_%s.json' % (O1.RAW, O1.stamp()), 'x'), indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1]
    dict(kdata=kdata, kbuild=kbuild, kgate=kgate, kfirst=kfirst, krun=lambda: krun(sys.argv[2]), rdata=rdata, rbuild=rbuild, rgate=rgate, rfirst=rfirst, rrun=lambda: rrun(sys.argv[2]))[cmd]()

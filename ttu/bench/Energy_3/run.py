"""Energy_3 (predictions: model/predictions_clover_energy.md): power and energy per query of CLOVER (non RT baseline, plain CUDA, no TTU code) on the inputs of our radius search and exact kNN rows,
RTX 6000 Ada, GPU 1 (TTU_GPU=1), same NVML sampler as Energy_2 (10 ms power samples, energy = their integral, the energy counter is not polled), sustained runs (>= 6 s and >= 3 calls after one discarded call),
K 16. Inputs from Energy_2 partb.py rdata and kdata (/dev/shm/occ, /dev/shm/knnx).

    run.py build | row NAME | all          rows: u65_hubs u65_warp u262_hubs u262_warp porto_hubs porto_warp   (/usr/bin/python3)"""
import glob, json, os, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Energy_2')); import sampler
TOP = '/dev/shm/e3'; RAW = '/local/scratch/a/cashman3/raw/e3'; PW = '/local/scratch/a/cashman3/thirdparty/pw/clv3'
ENV = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1', TTU_GPU='1')
K, SECS = 16, 6.0
ROWS = {  # name: (alg, points file, N, Q, sampled checks)
    'u65_hubs': (2, '/dev/shm/occ/pts_uni.csv', 65536, 65536, 1000), 'u65_warp': (1, '/dev/shm/occ/pts_uni.csv', 65536, 65536, 65536),
    'u262_hubs': (2, '/dev/shm/knnx/pts_uniform.csv', 262144, 262144, 1000), 'u262_warp': (1, '/dev/shm/knnx/pts_uniform.csv', 262144, 262144, 1000),
    'porto_hubs': (2, '/dev/shm/occ/pts_porto.csv', 1000000, 1000000, 1000), 'porto_warp': (1, '/dev/shm/occ/pts_porto.csv', 1000000, 65536, 1000)}


def stamp(): return time.strftime('%Y%m%dT%H%M%S')


def build():
    os.makedirs(TOP, exist_ok=True)
    subprocess.run(['nvcc', '-O3', '-DNDEBUG', '-arch=sm_89', '-std=c++20', '-w', '-I' + PW + '/include', '-DCLOVER_SRC=' + PW + '/src', HERE + '/clover_energy.cu'] + sorted(glob.glob(PW + '/include/treelogy/GPU/knearestneighbor/kdtree/gpu_non_lockstep/*.cu')) + ['-o', TOP + '/clover_energy'], check=True, env=ENV)


def idle_gpu():
    if subprocess.run(['nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(): sys.exit('STOP: GPU 1 has a compute process')


def row(name):
    alg, f, n, q, ch = ROWS[name]; os.makedirs(RAW, exist_ok=True); idle_gpu()
    idle = sampler.idle(4.0); out = '%s/%s_%s.json' % (RAW, name, stamp())
    with sampler.Sampler() as S:
        p = subprocess.run(['timeout', '-k', '2', '900', TOP + '/clover_energy', str(alg), f, str(n), str(q), str(K), str(SECS), str(ch), out], env=ENV, capture_output=True, text=True)
    if not os.path.exists(out): sys.exit('STOP %s rc %d\n%s%s' % (name, p.returncode, p.stdout[-1500:], p.stderr[-1500:]))
    j = json.load(open(out)); t0, t1 = j['t0'], j['t1']; e = S.energy(t0, t1); c, pw, u = S.window(t0, t1); n_calls = len(j['calls'])
    r = dict(row=name, alg=['bitonic', 'warpwise', 'hubs'][alg], points=n, queries=q, K=K, calls=n_calls, window_s=t1 - t0, call_s_median=st.median(j['calls']), warm_call_s=j['warm_s'], nvml_J=(e or 0) / 1000, nvml_W=(e or 0) / 1000 / (t1 - t0), mean_power_W=st.mean(pw), clock_median=st.median(c), clock_min=min(c), clock_max=max(c), util_mean=st.mean(u),
             idle_W=idle, gross_uJ_per_query=(e or 0) * 1e3 / (n_calls * q), net_uJ_per_query=((e or 0) / 1000 - idle * (t1 - t0)) * 1e6 / (n_calls * q), checked=j['checked'], wrong=j['wrong'], far=j['far'], invalid=j['invalid'], file=os.path.basename(out))
    print(json.dumps(r), flush=True)
    json.dump(r, open(out.replace('.json', '_row.json'), 'x'))
    if j['wrong'] or p.returncode: sys.exit('STOP: wrong %d rc %d' % (j['wrong'], p.returncode))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'build': build()
    elif c == 'row': row(sys.argv[2])
    else:
        for nm in ROWS: row(nm)

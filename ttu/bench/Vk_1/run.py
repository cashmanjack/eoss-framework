"""Vk_1 driver (predictions: model/predictions_vk_1.md). /usr/bin/python3 run.py shaders | vk WL | optix WL | unit WL | (WL: uniform, porto). GPU 1 chosen by UUID; each step alone; stop at the first failure.
Raw json in /local/scratch/a/cashman3/raw/vk1 (timestamped, never overwritten)."""
import glob, importlib.util, json, os, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = '/local/scratch/a/cashman3/raw/vk1'; TOP = '/dev/shm/vk1'; SWH = '/dev/shm/swhw/'
UUID = 'c035ff63-10f6-4120-f4bd-080ac5af46ba'
G = '/local/scratch/a/cashman3/thirdparty/vk/install/bin/glslang'
WL = {'uniform': dict(pts=SWH + 'pts_uniform.csv', q=SWH + 'q_uniform.csv', nq=262144, r='0.020999999716877937', cap=64),
      'porto': dict(pts=SWH + 'pts_porto.csv', q=SWH + 'q_porto.csv', nq=65536, r='4.290468041290296e-06', cap=512)}
LSS = (32, 64, 128, 256)
med = st.median


def idle():
    r = subprocess.run(['nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip(): sys.exit('STOP: GPU 1 has a compute process')


def shaders():
    for ls in LSS: subprocess.run([G, '-V', '--target-env', 'vulkan1.2', '-DLS=%d' % ls, HERE + '/rq.comp', '-o', '%s/rq_%d.spv' % (TOP, ls)], check=True, capture_output=True)


def vk(w):
    os.makedirs(RAW, exist_ok=True); d = WL[w]; rows = {}
    for ls in LSS:
        per = []
        for p in range(3):
            idle(); out = '%s/vk_%s_%d_p%d_%s.json' % (RAW, w, ls, p, time.strftime('%Y%m%dT%H%M%S'))
            r = subprocess.run(['timeout', '-k', '2', '60', TOP + '/vk_radius', UUID, '%s/rq_%d.spv' % (TOP, ls), d['pts'], d['q'], str(d['nq']), d['r'], str(d['cap']), '11', '0', out], capture_output=True, text=True)
            if r.returncode or not os.path.exists(out): sys.exit('STOP vulkan %s %d rc %d\n%s%s' % (w, ls, r.returncode, r.stdout[-800:], r.stderr[-800:]))
            j = json.load(open(out))
            if j['bad_vs_cpu'] or j['capped']: sys.exit('STOP vulkan wrong %s %d: %s' % (w, ls, {k: j[k] for k in ('bad_vs_cpu', 'capped')}))
            per.append(med(j['ms'][1:]))
        rows[ls] = med(per); print('%-8s vulkan local size %3d: %.4f ms (%s) blas %d bytes, %d queries exact' % (w, ls, rows[ls], ' '.join('%.4f' % x for x in per), j['blas_bytes'], j['checked']), flush=True)
    json.dump(rows, open('%s/vkrows_%s_%s.json' % (RAW, w, time.strftime('%Y%m%dT%H%M%S')), 'x'))


def optix(w):
    sys.path.insert(0, os.path.join(HERE, '..', 'SwHw_1'))
    spec = importlib.util.spec_from_file_location('swhw', os.path.join(HERE, '..', 'SwHw_1', 'run.py')); S = importlib.util.module_from_spec(spec); sys.modules['swhw'] = S; spec.loader.exec_module(S)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', '-I' + os.path.expanduser('~/optix_sdk/include'), '-I' + S.O.RE, '-DNOCOUNT', '-o', SWH + 'rtnn_dev_nocount.ptx', S.O.RE + '/rtnn_dev.cu'], check=True, env=S.O.ENV, capture_output=True)
    i = S.rinfo()[w]; per = []
    for p in range(3):
        S.K3.warm()
        j = S.O.invoke('%s/%s_s1' % (S.TOP, S.PRO(w)), 'vk_optix_%s_p%d' % (w, p), ['--mode', 'real', '--stats-only', '--optix-only', '--optix-repeat', '11', '--ptx', SWH + 'rtnn_dev_nocount.ptx'] + S.A.hopts('sched', i['cap']) + S.rargs(w))
        per.append(med(j['optix_ms'][1:])); print(w, 'OptiX program (NOCOUNT) %.4f ms, neighbours/q checked vs CPU: bad %s' % (per[-1], j.get('bad_ours_vs_cpu')), flush=True)
    print('%-8s OptiX program median of 3 processes: %.4f ms (%s)' % (w, med(per), ' '.join('%.4f' % x for x in per)))
    json.dump(per, open('%s/optix_%s_%s.json' % (RAW, w, time.strftime('%Y%m%dT%H%M%S')), 'x'))


def unit(w):
    spec = importlib.util.spec_from_file_location('hs2', os.path.join(HERE, '..', 'HwSw_2', 'run.py')); H = importlib.util.module_from_spec(spec); sys.modules['hs2'] = H; spec.loader.exec_module(H)
    d = WL[w]; key = w + 'f'
    H.WL[key] = dict(cap=d['cap'], total=d['nq'], args=['--load-pts', d['pts'], '--load-q', d['q'], '--r', d['r']], full=['--warps', '8', '--blocks', '1024' if w == 'uniform' else '256'])
    cfg, shape = ('sd', (8, 426)) if w == 'uniform' else ('qd', (14, 142)); per = []
    for p in range(3):
        H.W1.warm(); j = H.run_cfg('hw', key, cfg, shape, 'vk_unit_%s_p%d' % (w, p)); per.append(med(j['ttu_ms'][1:]))
    print('%-8s our RT unit kernel %s %s: %.4f ms (%s), all queries exact' % (w, cfg, shape, med(per), ' '.join('%.4f' % x for x in per)))
    json.dump(per, open('%s/unit_%s_%s.json' % (RAW, w, time.strftime('%Y%m%dT%H%M%S')), 'x'))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True); {'shaders': lambda: shaders(), 'vk': lambda: vk(sys.argv[2]), 'optix': lambda: optix(sys.argv[2]), 'unit': lambda: unit(sys.argv[2])}[sys.argv[1]]()

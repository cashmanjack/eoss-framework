"""Hit in the farthest of H entered instance boxes (predictions model/next6/predictions.md). OptiX only; device program Inst_1/inst_dev.cu. Builds under /dev/shm/far, 3 processes, GPU 1, raw there.   run.py build | go"""
import json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
TOP = '/dev/shm/far'


def build():
    os.makedirs(TOP, exist_ok=True)
    nv = B.HOME + '/opt/cuda-12.8/bin/nvcc'; I1 = HERE + '/../Inst_1'; inc = ['-I' + B.HOME + '/optix_sdk/include', '-I' + I1]
    subprocess.run([nv, '-O2', '-arch=sm_89', '-ptx'] + inc + ['-o', TOP + '/inst_dev.ptx', I1 + '/inst_dev.cu'], check=True)
    subprocess.run([nv, '-O2'] + inc + ['-o', TOP + '/far', HERE + '/far.cpp', '-lnvidia-ml', '-ldl'], check=True)
    print('built')


def go():
    runs = []
    for i in range(3):
        x = B.run([TOP + '/far', TOP + '/inst_dev.ptx'], TOP, B.env(), 900)
        assert x['rc'] == 0, x['stdout'][-2000:] + x['stderr'][-2000:]
        runs.append(x)
    with open('%s/far_%s.json' % (TOP, time.strftime('%Y%m%dT%H%M%S')), 'x') as f:
        json.dump(runs, f)
    d = {}; bad = 0
    for x in runs:
        for m in re.finditer(r'CASE N (\d+) H (\d+) ord (\d) sat (\d) \| cycles ([\d.]+) .*? mhz (\d+) \| bad (\d+)', x['stdout']):
            d.setdefault(tuple(int(v) for v in m.groups()[:4]), []).append(float(m[5])); bad += int(m[7])
    print('bad lanes', bad, '| cases', len(d))
    for sat in (0, 1):
        for o, lab in enumerate(('hit in nearest', 'hit in farthest', 'all miss')):
            print('%s %s' % ('saturated' if sat else 'one warp', lab))
            for H in (1, 2, 4, 8):
                print('  H %d | ' % H + ' | '.join('N %d %.1f' % (N, st.median(d[N, H, o, sat])) for N in (1, 2, 4, 8, 16, 64, 256, 1000) if (N, H, o, sat) in d))
    print('max spread %.2f%%' % max(100 * (max(v) - min(v)) / st.median(v) for v in d.values()))


if __name__ == '__main__':
    dict(build=build, go=go)[sys.argv[1]]()

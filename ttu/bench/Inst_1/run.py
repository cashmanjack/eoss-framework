"""Instance level cost (predictions model/next4/predictions.md). OptiX only. Builds under /dev/shm/inst, 3 processes, GPU 1, raw there.   run.py build | go"""
import json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
TOP = '/dev/shm/inst'


def build():
    os.makedirs(TOP, exist_ok=True)
    nv = B.HOME + '/opt/cuda-12.8/bin/nvcc'; inc = ['-I' + B.HOME + '/optix_sdk/include', '-I' + HERE]
    subprocess.run([nv, '-O2', '-arch=sm_89', '-ptx'] + inc + ['-o', TOP + '/inst_dev.ptx', HERE + '/inst_dev.cu'], check=True)
    subprocess.run([nv, '-O2'] + inc + ['-o', TOP + '/inst', HERE + '/inst.cpp', '-lnvidia-ml', '-ldl'], check=True)
    print('built')


def go():
    runs = []
    for i in range(3):
        x = B.run([TOP + '/inst', TOP + '/inst_dev.ptx'], TOP, B.env(), 600)
        assert x['rc'] == 0, x['stdout'][-2000:] + x['stderr'][-2000:]
        runs.append(x)
    with open('%s/inst_%s.json' % (TOP, time.strftime('%Y%m%dT%H%M%S')), 'x') as f:
        json.dump(runs, f)
    print(runs[0]['stdout'].split('\n')[0])
    print([l for l in runs[0]['stdout'].split('\n') if l.startswith('CONTROL')])
    d = {}
    for x in runs:
        for m in re.finditer(r'CASE narrow (\d) xform (\d) L (\d) miss (\d) sat (\d) \| cycles ([\d.]+) .*? mhz (\d+) \| bad (\d+) stack (\d+)', x['stdout']):
            k = tuple(int(v) for v in m.groups()[:5]); d.setdefault(k, []).append((float(m[6]), int(m[7]), int(m[8]), int(m[9])))
    print('bad lanes over all cases:', sum(v[2] for r in d.values() for v in r), '| cases', len(d))
    for narrow in (0, 1):
        for sat in (0, 1):
            for miss in (0, 1):
                for xf in (0, 1):
                    row = []
                    for L in (0, 1, 2, 3, 4, 8):
                        k = (narrow, xf if L else 0, L, miss, sat)
                        if k in d:
                            v = [a[0] for a in d[k]]; row.append('L%d %.1f (%.1f-%.1f) st%d' % (L, st.median(v), min(v), max(v), d[k][0][3]))
                    print('%s %s %s %s | %s' % ('narrow' if narrow else 'any   ', 'saturated' if sat else 'one warp ', 'miss' if miss else 'hit ', 'rotate  ' if xf else 'identity', ' | '.join(row)))


if __name__ == '__main__':
    dict(build=build, go=go)[sys.argv[1]]()

"""Tree build time of the three exact kNN versions on Porto (predictions: model/predictions_knn_build.md). GPU 1. Uses the /dev/shm/knnx builds of ttu/bench/Knn_3/run.py
(data, build, gate, variants, first). The build phase is split in four; two modes (build alone, whole search); 3 processes of 11 searches per version and mode, interleaved.

    /usr/bin/python3 run.py progs | time | report FILE"""
import importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('k3', os.path.join(HERE, '..', 'Knn_3', 'run.py')); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
M, O, TOP, RAW = K.M, K.O, K.TOP, K.RAW
sub = M.sub
VERS = (('program', 'fixedgu'), ('register heap program', 'fixedreggu'))
PARTS = ('aabb', 'mem', 'accel', 'free')


def progs():
    """The two programs as F571, with the build split in four, the input of the build printed in the discarded search (BUILDHASH) and a build only mode (BUILDONLY)."""
    env = dict(os.environ, PATH=os.path.expanduser('~/opt/cuda-12.8/bin') + ':' + os.environ['PATH'])
    for _, v in VERS:
        d = M.make('%s/bb_%s' % (TOP, v), v); h = d + '/knn_host.cu'
        sub(h, 'int main(int argc, char** argv) {', '''static double bbt[4]; static std::chrono::steady_clock::time_point bbp;
static void blap(int k) { const auto t = std::chrono::steady_clock::now(); bbt[k] += std::chrono::duration<double, std::milli>(t - bbp).count(); bbp = t; }
static size_t bh_temp, bh_out; static float* bh_boxes;

int main(int argc, char** argv) {''')
        sub(h, '    auto build_bvh = [&](float radius) {\n', '    auto build_bvh = [&](float radius) {\n        bbp = std::chrono::steady_clock::now();\n')
        sub(h, '        cudaStreamSynchronize(stream);\n\n        OptixBuildInput', '        cudaStreamSynchronize(stream); blap(0);\n\n        OptixBuildInput')
        sub(h, '        OptixTraversableHandle handle;\n        OPTIX_CHECK', '        blap(1); bh_temp = gasBufferSizes.tempSizeInBytes; bh_out = gasBufferSizes.outputSizeInBytes; bh_boxes = d_aabbs;\n        OptixTraversableHandle handle;\n        OPTIX_CHECK')
        sub(h, '        cudaStreamSynchronize(stream);\n        cudaFree(d_temp);\n', '        cudaStreamSynchronize(stream); blap(2);\n        cudaFree(d_temp); blap(3);\n')
        sub(h, '    double ph[5] = {0};', '    bbt[0] = bbt[1] = bbt[2] = bbt[3] = 0;\n    double ph[5] = {0};')
        sub(h, '        cudaStreamSynchronize(stream); lap(0);\n', '''        cudaStreamSynchronize(stream); lap(0);
        if (rep == 0 && getenv("BUILDHASH")) {
            std::vector<unsigned char> b((size_t)num_data * 24); CUDA_CHECK(cudaMemcpy(b.data(), bh_boxes, b.size(), cudaMemcpyDeviceToHost));
            unsigned long long f = 1469598103u; for (unsigned char c : b) f = (f ^ c) * 16777619u;
            printf("BH round %d temp %zu output %zu boxes %08x\\n", round, bh_temp, bh_out, (unsigned)(f ^ (f >> 32))); lap(4);
        }
        if (getenv("BUILDONLY")) { current_radius *= mult; if (round >= 11) break; continue; }
''')
        sub(h, '    lap(4);\n    CUDA_CHECK(cudaMemcpy(res.data()', '    lap(4);\n    printf("BB rep %d aabb %.6f mem %.6f accel %.6f free %.6f straddles 0\\n", rep, bbt[0], bbt[1], bbt[2], bbt[3]);\n    CUDA_CHECK(cudaMemcpy(res.data()')
        p = subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-I' + os.path.expanduser('~/optix_sdk/include'), '-o', 'knn_host', 'knn_host.cu', 'aabb.cu', 'pack.cu', '-lcuda'], cwd=d, env=env, capture_output=True, text=True)
        if p.returncode: sys.exit(p.stderr)
        print(d, 'built')


def parse(text):
    rows, bh = {}, []
    for line in text.splitlines():
        t = line.split()
        if line.startswith('BB rep'): rows.setdefault(int(t[2]), {}).update({t[i]: float(t[i + 1]) for i in range(3, len(t), 2)})
        elif line.startswith('BH round'): bh.append(tuple(t[2:]))
        elif line.startswith('E2E rep'): rows.setdefault(int(t[2]), {}).update(total=float(t[t.index('total') + 1]), tree_build=float(t[t.index('tree_build') + 1]))
    return [rows[i] for i in sorted(rows)], bh


def one(what, v, mode):
    K.warm()
    if v == 'ours':   # the gated wrapper (rtnn_run.py), keeping the host's printed lines
        lf = '%s/lists_bbours_%s.bin' % (RAW, O.stamp())
        extra = ['--e2e-build-only'] if mode == 'alone' else ['--e2e-lists', lf]
        B = K.base_env(); B.idle_check()
        p = subprocess.run([O.VENV, O.RE + '/rtnn_run.py', K.bdir(64, '_s1'), RAW, 'bb_%s' % mode, '--mode', 'real', '--stats-only'] + K.hopts(64) + K.e2e_args('porto', 11, extra), capture_output=True, text=True, env=dict(O.ENV, BUILDHASH='1'), timeout=120)
        open('%s/bb_ours_%s_%s.txt' % (RAW, mode, O.stamp()), 'x').write(p.stdout + p.stderr)
        if p.returncode or 'exit 0' not in p.stdout: sys.exit('STOP ours %s\n%s' % (mode, (p.stdout + p.stderr)[-2000:]))
        _, bh = parse(p.stdout)
        j = json.load(open([l.split('raw file ')[1].strip() for l in p.stdout.splitlines() if 'raw file ' in l][-1]))
        if j['ttu_status'] != 'no error' or j['unfinished']: sys.exit('STOP ours %s: %s' % (mode, j['ttu_status']))
        rows = [dict(aabb=r['bb_aabb'], mem=r['bb_mem'], accel=r['bb_accel'], free=r['bb_free'], straddles=r['straddles'], tree_build=r['tree_build'], total=r['total']) for r in j['reps']]
    else:
        lf = '%s/lists_bb_%s_%s.bin' % (RAW, v, O.stamp())
        B = K.base_env(); B.idle_check(); d = '%s/bb_%s' % (TOP, v)
        env = dict(B.env(), E2E='11', BUILDHASH='1', **({'BUILDONLY': '1'} if mode == 'alone' else {'LISTS': lf}))
        p = subprocess.run(['timeout', '-k', '2', '600', d + '/knn_host', K.pts_file('porto'), K.q_file('porto'), '16', repr(K.SETS['porto']['r0'])], cwd=d, env=env, capture_output=True, text=True)
        open('%s/bb_%s_%s_%s.txt' % (RAW, v, mode, O.stamp()), 'x').write(p.stdout + p.stderr)
        if p.returncode: sys.exit('STOP %s %s\n%s' % (v, mode, (p.stdout + p.stderr)[-2000:]))
        rows, bh = parse(p.stdout)
    wrong = None
    if mode == 'search':
        a = np.fromfile(lf, np.uint32).reshape(-1, 32)
        ids, d_ = (a[:, :16], a[:, 16:]) if v == 'ours' else (a[:, 0::2], a[:, 1::2])
        wrong = K.wrong('porto', ids.copy(), d_.copy().view(np.float32))
        if wrong: sys.exit('STOP wrong %d' % wrong)
    assert len(rows) == 11
    return rows[1:], bh, wrong


def time_():
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(K.A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = []
    allv = VERS + (('ours', 'ours'),)
    for rnd in range(3):
        for mode in ('alone', 'search'):
            for what, v in allv:
                rows, bh, w = one(what, v, mode)
                out.append(dict(round=rnd, mode=mode, version=what, rows=rows, build_input=bh, wrong=w))
                print(rnd, mode, what, 'build %.2f total %.2f wrong %s' % (st.median(r['tree_build'] for r in rows), st.median(r['total'] for r in rows), w), flush=True)
    f = '%s/bb_%s.json' % (RAW, O.stamp()); json.dump(out, open(f, 'x'), indent=1); print(f); report(f)


def report(f):
    out = json.load(open(f))
    inputs = {json.dumps(x['build_input']) for x in out}
    print('build input (temp size, output size, box bytes hash per round): %d distinct over %d processes, %d rounds each' % (len(inputs), len(out), len(out[0]['build_input'])))
    for mode in ('alone', 'search'):
        print('\n%s: ms, median of 30 (min to max for the build)\n| version | box kernel | memory calls | accel build | free | tree build |' % mode)
        for what in ('program', 'register heap program', 'ours'):
            R = [r for x in out if x['mode'] == mode and x['version'] == what for r in x['rows']]
            m = lambda k: st.median(r[k] for r in R)
            tb = [r['tree_build'] for r in R]
            print('| %s (n %d) | %s | %.2f (%.2f to %.2f) |%s' % (what, len(R), ' | '.join('%.2f' % m(k) for k in PARTS), m('tree_build'), min(tb), max(tb), ' total %.2f straddles %s' % (m('total'), sorted({int(r.get('straddles', 0)) for r in R}))))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'progs': progs, 'time': time_, 'report': lambda: report(sys.argv[2])}[sys.argv[1]]()

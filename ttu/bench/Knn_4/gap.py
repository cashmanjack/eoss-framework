"""Follow up: the program (fixedgu), trees alone, with an idle host wait after each tree. Needs run.py progs. GPU 1.   /usr/bin/python3 gap.py"""
import importlib.util, json, os, statistics as st, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('k4', os.path.join(HERE, 'run.py')); R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
K, O, TOP, RAW, sub = R.K, R.O, R.TOP, R.RAW, R.sub
d = TOP + '/bb_gap'
K.M.make(d, 'fixedgu'); h = d + '/knn_host.cu'
# the same four part timers as run.py progs, taken from its patched file, then the memory calls split in three and the wait
import shutil
shutil.copy(TOP + '/bb_fixedgu/knn_host.cu', h)
sub(h, 'static double bbt[4];', 'static double bbm[3]; static double bbt[4];')
sub(h, '        OptixAccelBufferSizes gasBufferSizes;\n', '        auto m0 = std::chrono::steady_clock::now(); OptixAccelBufferSizes gasBufferSizes;\n')
sub(h, '        void *d_temp, *d_output;\n        CUDA_CHECK(cudaMalloc(&d_temp, gasBufferSizes.tempSizeInBytes));\n', '        void *d_temp, *d_output; auto m1 = std::chrono::steady_clock::now();\n        CUDA_CHECK(cudaMalloc(&d_temp, gasBufferSizes.tempSizeInBytes)); auto m2 = std::chrono::steady_clock::now();\n')
sub(h, '        blap(1); bh_temp', '        blap(1); { auto m3 = std::chrono::steady_clock::now(); auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); }; bbm[0] += ms(m0, m1); bbm[1] += ms(m1, m2); bbm[2] += ms(m2, m3); } bh_temp')
sub(h, '        if (getenv("BUILDONLY")) { current_radius *= mult;', '        if (getenv("GAPUS")) { auto w = std::chrono::steady_clock::now() + std::chrono::microseconds(atoi(getenv("GAPUS"))); while (std::chrono::steady_clock::now() < w) {} lap(4); }\n        if (getenv("BUILDONLY")) { current_radius *= mult;')
sub(h, '    bbt[0] = bbt[1] = bbt[2] = bbt[3] = 0;\n', '    bbt[0] = bbt[1] = bbt[2] = bbt[3] = 0; bbm[0] = bbm[1] = bbm[2] = 0;\n')
sub(h, '    printf("BB rep %d aabb', '    printf("BM rep %d size %.6f temp %.6f out %.6f\\n", rep, bbm[0], bbm[1], bbm[2]);\n    printf("BB rep %d aabb')
env = dict(os.environ, PATH=os.path.expanduser('~/opt/cuda-12.8/bin') + ':' + os.environ['PATH'])
subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-I' + os.path.expanduser('~/optix_sdk/include'), '-o', 'knn_host', 'knn_host.cu', 'aabb.cu', 'pack.cu', '-lcuda'], cwd=d, env=env, check=True)
out = []
for pas in range(3):
    for gap in (0, 1000, 2000, 4000, 8000):
        K.warm(); B = K.base_env(); B.idle_check()
        p = subprocess.run(['timeout', '-k', '2', '600', d + '/knn_host', K.pts_file('porto'), K.q_file('porto'), '16', repr(K.SETS['porto']['r0'])], cwd=d, env=dict(B.env(), E2E='11', BUILDONLY='1', GAPUS=str(gap)), capture_output=True, text=True)
        open('%s/bbgap_%d_%s.txt' % (RAW, gap, O.stamp()), 'x').write(p.stdout + p.stderr)
        if p.returncode: sys.exit('STOP ' + p.stderr[-1000:])
        rows, _ = R.parse(p.stdout)
        bm = [dict((t[i], float(t[i + 1])) for i in range(3, len(t), 2)) for t in (l.split() for l in p.stdout.splitlines() if l.startswith('BM rep'))]
        out.append(dict(gap_us=gap, rows=[dict(r, **m) for r, m in zip(rows[1:], bm[1:])]))
json.dump(out, open('%s/bbgap_%s.json' % (RAW, O.stamp()), 'x'), indent=1)
print('| wait per tree ms | size query | temp alloc | output alloc | memory calls | accel build | tree build (11 trees, median of 30) |')
for gap in (0, 1000, 2000, 4000, 8000):
    rr = [r for x in out if x['gap_us'] == gap for r in x['rows']]
    print('| %d | %s |' % (gap // 1000, ' | '.join('%.2f' % st.median(r[k] for r in rr) for k in ('size', 'temp', 'out', 'mem', 'accel', 'tree_build'))))

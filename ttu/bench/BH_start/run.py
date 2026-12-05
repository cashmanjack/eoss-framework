"""RT-BarnesHut startup (predictions model/next3/predictions.md): a copy of ~/OWLRayTracing under /dev/shm/bhtime with timestamp prints only; the original is not touched.
    run.py build | go      go: stock and timed copy, 5 runs each, interleaved, g100k and g1M; times from process creation (the monotonic clock)"""
import json, os, shutil, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
H = B.HOME; TOP = '/dev/shm/bhtime'
T = '#include <cstdio>\n#include <ctime>\nstatic inline void bhT(const char *n) { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); fprintf(stderr, "BHT %s %.6f\\n", n, t.tv_sec + 1e-9 * t.tv_nsec); }\n'


def sub(p, a, b):
    s = open(p).read(); assert s.count(a) == 1, (p, a, s.count(a)); open(p, 'w').write(s.replace(a, b))


def build():
    shutil.rmtree(TOP, ignore_errors=True)
    shutil.copytree(H + '/OWLRayTracing', TOP + '/src', ignore=shutil.ignore_patterns('build', '.git'), symlinks=True)
    h = TOP + '/src/samples/cmdline/s01-rtbarneshut/hostCode.cu'
    sub(h, 'int gpuDeviceID = 1;\nOWLContext context = owlContextCreate(&gpuDeviceID, 1);\nOWLModule module = owlModuleCreate(context, deviceCode_ptx);',
        'int gpuDeviceID = 1;\nstatic int bhA = (bhT("global_before_context"), 0);\nOWLContext context = owlContextCreate(&gpuDeviceID, 1);\nstatic int bhB = (bhT("context_made"), 0);\nOWLModule module = owlModuleCreate(context, deviceCode_ptx);\nstatic int bhC = (bhT("module_made"), 0);')
    sub(h, 'int main(int ac, char **av) {\n', 'int main(int ac, char **av) {\n  bhT("main");\n')
    for i, g in enumerate(('vector<CustomRay> primaryLaunchRays(NUM_POINTS);', 'vector<CustomRay> orderedPrimaryLaunchRays(NUM_POINTS);', 'vector<float> computedForces(NUM_POINTS, 0.0f);', 'vector<float> cpuComputedForces(NUM_POINTS, 0.0f);')):
        sub(h, g, 'static int bhG%da = (bhT("before_global_%d"), 0);\n%s\nstatic int bhG%db = (bhT("after_global_%d"), 0);' % (i, i, g, i, i))
    s = open(h).read(); open(h, 'w').write(T + '__attribute__((constructor(101))) static void bhFirst() { bhT("first_initializer"); }\n' + s)
    d = TOP + '/src/owl/DeviceContext.cpp'
    sub(d, '    cudaFree(0);\n', '    bhT("owl_enter");\n    cudaFree(0);\n    bhT("cuda_initialized");\n')
    sub(d, '      OPTIX_CHECK(optixInit());\n', '      bhT("before_optixInit");\n      OPTIX_CHECK(optixInit());\n      bhT("optixInit_done");\n')
    sub(d, '    OWL_CUDA_CHECK(cudaSetDevice(cudaDeviceID));\n', '    bhT("device_enter");\n    OWL_CUDA_CHECK(cudaSetDevice(cudaDeviceID));\n')
    sub(d, '    OPTIX_CHECK(optixDeviceContextCreate(cudaContext, 0, &optixContext));\n', '    bhT("cuda_context_ready");\n    OPTIX_CHECK(optixDeviceContextCreate(cudaContext, 0, &optixContext));\n    bhT("optix_context_made");\n')
    s = open(d).read(); i = s.index('#include'); open(d, 'w').write(s[:i] + T + s[i:])
    os.makedirs(TOP + '/build')
    for c in (['cmake', TOP + '/src', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=89', '-DCMAKE_CUDA_COMPILER=' + H + '/opt/cuda-12.8/bin/nvcc', '-DCUDA_TOOLKIT_ROOT_DIR=' + H + '/opt/cuda-12.8', '-DOptiX_INSTALL_DIR=' + H + '/optix_sdk'], ['make', '-j16', 'rtbarneshut']):
        p = subprocess.run(c, cwd=TOP + '/build', capture_output=True, text=True, env=dict(os.environ, PATH=H + '/opt/cuda-12.8/bin:' + os.environ['PATH']))
        if p.returncode:
            sys.exit('build failed\n' + p.stdout[-3000:] + p.stderr[-3000:])
    print('built', os.path.exists(TOP + '/build/rtbarneshut'))


def go():
    bins = dict(stock=(H + '/OWLRayTracing/build/rtbarneshut', H + '/OWLRayTracing/build'), timed=(TOP + '/build/rtbarneshut', TOP + '/build'))
    out = {}
    for name, f in (('g100k', 'bh2_g100k.txt'), ('g1M', 'bh2_g1M.txt')):
        runs = {b: [] for b in bins}
        for i in range(5):
            for b, (exe, cwd) in bins.items():
                B.idle_check()
                subprocess.run([B.WARM_BIN, str(B.WARM_MS)], env=B.env(), check=True, capture_output=True)
                t0 = time.monotonic(); got = {}
                p = subprocess.Popen(['timeout', '-k', '2', '600', 'stdbuf', '-oL', '-eL', exe, 'treelogy', H + '/thirdparty/base_data/' + f], cwd=cwd, env=B.env(cuda_visible='0,1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
                for line in p.stdout:
                    now = time.monotonic() - t0
                    if line.startswith('BHT '):
                        _, n, v = line.split(); got.setdefault(n, float(v) - t0)
                    elif 'Starting run' in line:
                        got['first_line'] = now
                assert p.wait() == 0
                got['exit'] = time.monotonic() - t0; runs[b].append(got)
        out[name] = runs
        print(name, 'stock: first line %.3f exit %.3f | timed copy: first line %.3f exit %.3f' % tuple(st.median([r[k] for r in runs[b]]) for b in bins for k in ('first_line', 'exit')))
        prev = 0.0
        for k in sorted(runs['timed'][0], key=lambda k: runs['timed'][0][k]):
            if k in ('exit', 'first_line'):
                continue
            t = st.median([r[k] for r in runs['timed']]); print('   up to %-24s %.4f s (+%.4f)' % (k, t, t - prev)); prev = t
    with open('%s/bhstart_%s.json' % (TOP, time.strftime('%Y%m%dT%H%M%S')), 'x') as fo:
        json.dump(out, fo)


if __name__ == '__main__':
    dict(build=build, go=go)[sys.argv[1]]()

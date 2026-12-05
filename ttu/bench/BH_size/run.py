"""RT-BarnesHut: the four global arrays sized to the input (predictions model/next4/predictions.md). Two copies of ~/OWLRayTracing under /dev/shm/bhsize; the original is not touched.
base = unchanged plus a force dump behind BH_DUMP (device sync first); sized = base plus the size change. Same compiler and flags.
    run.py build | forces | time"""
import json, os, shutil, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
H = B.HOME; TOP = '/dev/shm/bhsize'
INPUTS = (('g100k', 'bh2_g100k.txt', 100000), ('g1M', 'bh2_g1M.txt', 1000000))


def sub(p, a, b, n=1):
    s = open(p).read(); assert s.count(a) == n, (p, a, s.count(a)); open(p, 'w').write(s.replace(a, b))


def dump(h):
    sub(h, '  const float *rtComputedForces = (const float *)owlBufferGetPointer(ComputedForcesBuffer,0);\n',
        '  const float *rtComputedForces = (const float *)owlBufferGetPointer(ComputedForcesBuffer,0);\n  if (const char *bhd = getenv("BH_DUMP")) { cudaDeviceSynchronize(); FILE *bf = fopen(bhd, "wbx"); fwrite(rtComputedForces, sizeof(float), points.size(), bf); fclose(bf); }\n')


def sized(h):
    sub(h, 'vector<CustomRay> primaryLaunchRays(NUM_POINTS);', 'vector<CustomRay> primaryLaunchRays;')
    sub(h, 'vector<CustomRay> orderedPrimaryLaunchRays(NUM_POINTS);', 'vector<CustomRay> orderedPrimaryLaunchRays;')
    sub(h, 'vector<float> computedForces(NUM_POINTS, 0.0f);', 'vector<float> computedForces;')
    sub(h, 'vector<float> cpuComputedForces(NUM_POINTS, 0.0f);', 'vector<float> cpuComputedForces;')
    # the two input branches (treelogy, csv) write element launchIndex: append it first
    s = open(h).read(); a = 'primaryLaunchRays[launchIndex].pointID = launchIndex;'; n = s.count(a); assert n == 2, n
    open(h, 'w').write(s.replace(a, 'primaryLaunchRays.emplace_back(); ' + a))
    sub(h, '  auto tree_to_dfs_time_start = chrono::steady_clock::now();\n',
        '  orderedPrimaryLaunchRays.resize(points.size()); computedForces.resize(points.size(), 0.0f); cpuComputedForces.resize(points.size(), 0.0f);\n  auto tree_to_dfs_time_start = chrono::steady_clock::now();\n')


def build():
    env = dict(os.environ, PATH=H + '/opt/cuda-12.8/bin:' + os.environ['PATH'])
    for name, mods in (('base', [dump]), ('sized', [dump, sized])):
        d = '%s/%s' % (TOP, name); shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(H + '/OWLRayTracing', d + '/src', ignore=shutil.ignore_patterns('build', '.git'), symlinks=True)
        for m in mods:
            m(d + '/src/samples/cmdline/s01-rtbarneshut/hostCode.cu')
        os.makedirs(d + '/build')
        for c in (['cmake', d + '/src', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=89', '-DCMAKE_CUDA_COMPILER=' + H + '/opt/cuda-12.8/bin/nvcc', '-DCUDA_TOOLKIT_ROOT_DIR=' + H + '/opt/cuda-12.8', '-DOptiX_INSTALL_DIR=' + H + '/optix_sdk'], ['make', '-j16', 'rtbarneshut']):
            p = subprocess.run(c, cwd=d + '/build', env=env, capture_output=True, text=True)
            if p.returncode:
                sys.exit(name + ' build failed\n' + p.stdout[-3000:] + p.stderr[-3000:])
        print(name, 'built', flush=True)


def bins():
    return dict(stock=(H + '/OWLRayTracing/build/rtbarneshut', H + '/OWLRayTracing/build'), base=(TOP + '/base/build/rtbarneshut', TOP + '/base/build'), sized=(TOP + '/sized/build/rtbarneshut', TOP + '/sized/build'))


def forces():
    res = {}
    for name, f, n in INPUTS:
        got = {}
        for tag, b in (('base1', 'base'), ('base2', 'base'), ('sized1', 'sized'), ('sized2', 'sized')):
            exe, cwd = bins()[b]; d = '%s/f_%s_%s_%s.f32' % (TOP, name, tag, time.strftime('%H%M%S'))
            x = B.run([exe, 'treelogy', H + '/thirdparty/base_data/' + f], cwd, B.env(cuda_visible='0,1', extra={'BH_DUMP': d}), 600); assert x['rc'] == 0, x['stderr']
            got[tag] = np.fromfile(d, np.float32); assert len(got[tag]) == n
        a = got['base1']
        res[name] = {t: int((v.view(np.uint32) != a.view(np.uint32)).sum()) for t, v in got.items()}
        res[name].update(nonzero=int((a != 0).sum()), finite=int(np.isfinite(a).sum()))
        print(name, 'bodies', n, 'bit differences from base1:', res[name], flush=True)
    with open('%s/forces_%s.json' % (TOP, time.strftime('%Y%m%dT%H%M%S')), 'x') as fo:
        json.dump(res, fo)


def timing():
    out = {}
    for name, f, n in INPUTS:
        runs = {b: [] for b in bins()}
        for i in range(7):
            for b, (exe, cwd) in bins().items():
                x = B.run([exe, 'treelogy', H + '/thirdparty/base_data/' + f], cwd, B.env(cuda_visible='0,1'), 600); assert x['rc'] == 0, x['stderr']
                runs[b].append(dict(wall_s=x['wall_s'], full=x['clock']['full_clock'], stdout=x['stdout'][-600:]))
        out[name] = runs
        for b in runs:
            w = [r['wall_s'] for r in runs[b]]
            import re
            force = st.median(float(re.search(r'Force Calculations time: (\S+)', r['stdout'])[1]) for r in runs[b])
            print('%-5s %-5s wall %.3f s (%.3f to %.3f), force timer %.4f s, full clock %d/7' % (name, b, st.median(w), min(w), max(w), force, sum(r['full'] for r in runs[b])), flush=True)
    with open('%s/time_%s.json' % (TOP, time.strftime('%Y%m%dT%H%M%S')), 'x') as fo:
        json.dump(out, fo)


if __name__ == '__main__':
    os.makedirs(TOP, exist_ok=True)
    dict(build=build, forces=forces, time=timing)[sys.argv[1]]()

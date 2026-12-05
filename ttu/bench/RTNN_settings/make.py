"""RTNN builds for the settings comparison, per K (knn mode compiles K in): clean = ~/rtnn plus compatibility edits only (no probe, no timer, no check);
check = the same plus the output check after all timers, with a sampled dump for exactness. Under /dev/shm/rtnnset. CPU only."""
import importlib.util, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('fix', os.path.join(HERE, '..', 'RTNN_fix', 'make.py')); F = importlib.util.module_from_spec(sp); sp.loader.exec_module(F)
H = F.H; TOP = '/dev/shm/rtnnset'


def compat(d):
    n = d + '/src/optixNSearch/'
    s = open(n + 'sort.cpp').read(); open(n + 'sort.cpp', 'w').write('#include <thrust/host_vector.h>\n' + s)
    F.sub(n + 'geometry.cu', '#include "helpers.h"\n', '#include "helpers.h"\n__device__ __forceinline__ float uint_as_float(unsigned int x) { return __uint_as_float(x); }\n__device__ __forceinline__ unsigned int float_as_uint(float x) { return __float_as_uint(x); }\n')


def check(d):
    n = d + '/src/optixNSearch/'
    c = F.CHECK
    a = '      for (int b = 0; b < state.numOfBatches; b++) {\n'
    assert a in c
    c = c.replace(a, '      FILE* df = getenv("RTNN_DUMP") ? fopen(getenv("RTNN_DUMP"), "wb") : nullptr; unsigned long long seen = 0;\n' + a)
    a = '          nq++; cnt += n;'
    assert a in c
    c = c.replace(a, '''          if (df && seen++ % 199 == 0) { fwrite(&Q, 4, 3, df); for (unsigned k = 0; k < state.knn; k++) { float d2 = -1.0f; if (k < n) { const float3 P = state.h_points[r[k]]; const float x = P.x - Q.x, y = P.y - Q.y, z = P.z - Q.z; d2 = x * x + y * y + z * z; } fwrite(&d2, 4, 1, df); } }
''' + a)
    a = '      printf("CHECK'
    assert a in c
    c = c.replace(a, '      if (df) fclose(df);\n' + a)
    F.sub(n + 'main.cpp', '    if(state.sanCheck) sanityCheck(state);', c)


if __name__ == '__main__':
    env = dict(os.environ, PATH=H + '/opt/cuda-12.8/bin:' + os.environ['PATH'])
    for K in (5, 50, 128):
        for name, mods in (('clean', [compat]), ('check', [compat, check])):
            d = '%s/%s%d' % (TOP, name, K); shutil.rmtree(d, ignore_errors=True); os.makedirs(d + '/build')
            shutil.copytree(H + '/rtnn/include', d + '/include'); shutil.copytree(H + '/rtnn/src', d + '/src', ignore=shutil.ignore_patterns('build'))
            for f in mods:
                f(d)
            for c in (['cmake', d + '/src', '-DCMAKE_BUILD_TYPE=Release', '-DKNN=%d' % K, '-DCUDA_TOOLKIT_ROOT_DIR=' + H + '/opt/cuda-12.8', '-DCMAKE_CXX_COMPILER=' + H + '/thirdparty/div1/cxx.sh', '-DOptiX_INSTALL_DIR=' + d], ['make', '-j16']):
                p = subprocess.run(c, cwd=d + '/build', env=env, capture_output=True, text=True)
                if p.returncode:
                    sys.exit(name + str(K) + ' build failed\n' + p.stdout[-3000:] + p.stderr[-3000:])
            print(name, K, 'built', flush=True)

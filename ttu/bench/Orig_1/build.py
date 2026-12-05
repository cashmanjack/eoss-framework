"""The original TrueKNN (vani-nag/OWLRayTracing d50b109, samples/s01-trueknn), cloned to SRC (third party, not kept in git).
Builds in a NEW directory /var/tmp/cashman3_tk/tkorig_build: orig = build fixes + observer; fix = the same + the stop rule fix.
Observer: after the program's own timer, if NBOUT is set, write the final neighbor buffer to that new file.
Build fixes (3 lines of the OWL library, 2026-11-17): no ::saturate in CUDA 12.8, optixModuleCreateFromPTX renamed, PTX scrubber also matches ",_optix_"."""
import os, shutil, subprocess
SRC = '/var/tmp/cashman3_tk/tkorig_20261205/src'; D = '/var/tmp/cashman3_tk/tkorig_build'; HOME = os.path.expanduser('~')
assert subprocess.run(['git', '-C', SRC, 'status', '--porcelain'], capture_output=True, text=True, check=True).stdout == ''
assert subprocess.run(['git', '-C', SRC, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True).stdout.startswith('d50b109')


def edit(path, old, new):
    s = open(path).read()
    assert s.count(old) == 1, (path, old, s.count(old))
    open(path, 'w').write(s.replace(old, new))


env = dict(os.environ); env['PATH'] = HOME + '/opt/cuda-12.8/bin:' + env['PATH']; env.setdefault('CUDACXX', HOME + '/opt/cuda-12.8/bin/nvcc')
os.makedirs(D + '/bin')                                    # refuses to reuse the build directory
for name in ('orig', 'fix'):
    T = D + '/' + name
    shutil.copytree(SRC, T + '/src', ignore=shutil.ignore_patterns('.git'))
    edit(T + '/src/owl/include/owl/common/owl-common.h', 'using ::saturate;', '// using ::saturate;')
    edit(T + '/src/owl/Module.cpp', 'if (line.find(" _optix_") != line.npos)', 'if (line.find(" _optix_") != line.npos || line.find(",_optix_") != line.npos)')
    edit(T + '/src/owl/Module.cpp', 'optixModuleCreateFromPTX(', 'optixModuleCreate(')
    S = T + '/src/samples/s01-trueknn'
    edit(S + '/hostCode.cpp', '  owlContextDestroy(context);', '''  if (getenv("NBOUT")) {  // observer, after the program's own timer
    FILE *o_ = fopen(getenv("NBOUT"), "wbx");
    const size_t n_ = (size_t)Spheres.size() * knn;
    if (!o_ || fwrite(owlBufferGetPointer(frameBuffer, 0), sizeof(Neigh), n_, o_) != n_) return 5;
    fclose(o_);
  }

  owlContextDestroy(context);''')
    if name == 'fix':
        edit(S + '/deviceCode.cu', '\t\towl::traceRay(self.world, ray, color);\n', '''\t\towl::traceRay(self.world, ray, color);
\t\t// fix: stop only when K neighbors are listed and the Kth is within this round's radius
\t\toptixLaunchParams.frameBuffer[xID * knn].numNeighbors = optixLaunchParams.frameBuffer[xID * knn + knn - 1].dist <= optixLaunchParams.distRadius ? 0 : 1;
''')
    cm = ['cmake', '-S', T + '/src', '-B', T + '/build', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-DCMAKE_CXX_COMPILER=' + HOME + '/thirdparty/div1/cxx.sh',
          '-DOptiX_INSTALL_DIR=' + HOME + '/optix_sdk', '-DOptiX_ROOT_DIR=' + HOME + '/optix_sdk']
    for cmd, log in ((cm, 'cmake.log'), (['make', '-C', T + '/build', '-j16', 'sample01-trueknn'], 'make.log')):
        with open(T + '/' + log, 'x') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
    exe = subprocess.run(['find', T + '/build', '-name', 'sample01-trueknn', '-type', 'f'], capture_output=True, text=True, check=True).stdout.split()
    shutil.copy(exe[0], D + '/bin/' + name)
    print('built', name, flush=True)

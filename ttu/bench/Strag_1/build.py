"""The fixed TrueKNN port (Dir_3 clean_fix) plus the straggler finisher (brute.cu, ours), built in a NEW directory on local disk.
Host change, only in the TK_REP loop of Dir_3/build.py (our own lines): after a round, if at most TK_STRAG queries are still active (unset or 0 = off),
no refit and no further round: brute_knn computes their lists, which are written into the host copy of the neighbor buffer.
Third party code is only copied and edited outside the repository."""
import os, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); HOME = os.path.expanduser('~')
SRC = '/var/tmp/cashman3_tk/tkfix/clean_fix'; OWL = '/var/tmp/cashman3_tk/tkdir/owl'; D = '/var/tmp/cashman3_tk/tkstrag'


def sub(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


os.makedirs(D)                                            # refuses to reuse a build directory
shutil.copy(SRC + '/CMakeLists.txt', D); shutil.copytree(SRC + '/src', D + '/src'); os.symlink(OWL, D + '/owl')
S = D + '/src/s03-trueknn'
for f in ('brute.cu', 'brute.h'):
    shutil.copy(HERE + '/' + f, S)
c = open(S + '/CMakeLists.txt').read()
open(S + '/CMakeLists.txt', 'w').write(sub(c, 'add_executable(sample03-trueknn hostCode.cpp)', 'add_executable(sample03-trueknn hostCode.cpp brute.cu)'))
h = open(S + '/hostCode.cpp').read()
h = sub(h, '#include "deviceCode.h"\n#include "lanehist.h"\n', '#include "deviceCode.h"\n#include "lanehist.h"\n#include "brute.h"\n')
h = sub(h, 'double launch_ms = 0; int rounds = 0; bool done = false;\n', '''double launch_ms = 0; int rounds = 0; bool done = false;
    const int strag = getenv("TK_STRAG") ? atoi(getenv("TK_STRAG")) : 0; int strag_n = 0; double strag_ms = 0;
''')
start = h.index('      done = true;\n      for (size_t j = 0; j < Spheres.size(); j++) if (fbHost[j * knn].numNeighbors > 0) { done = false; radius *= 2;')
end = h.index('\n', h.index('\n', start) + 1) + 1
refit = h[start:end]
h = h[:start] + '''      if (strag > 0) {
        std::vector<int> act; auto ta = std::chrono::steady_clock::now();
        for (size_t j = 0; j < Spheres.size() && (int)act.size() <= strag; j++) if (fbHost[j * knn].numNeighbors > 0) act.push_back((int)j);
        if (act.empty()) { done = true; continue; }   // that scan saw every query: do not scan the buffer a second time
        if ((int)act.size() <= strag) {
          std::vector<int> bi; std::vector<float> bd; static_assert(sizeof(Sphere) == 12, "point layout");
          const int err = brute_knn((const float *)Spheres.data(), (int)Spheres.size(), act, knn, bi, bd);
          if (err) { fprintf(stderr, "brute_knn error %d\\n", err); return 7; }
          for (size_t a = 0; a < act.size(); ++a) for (int c = 0; c < knn; ++c) { Neigh &e = fbHost[(size_t)act[a] * knn + c]; e.ind = bi[a * knn + c]; e.dist = sqrtf(bd[a * knn + c]); e.numNeighbors = 0; }
          strag_n = (int)act.size(); strag_ms = us(ta); done = true; continue;
        }
      }
''' + refit + h[end:]
h = sub(h, 'printf("REP %d rounds %d build_ms %.3f reset_ms %.3f launch_ms %.3f total_ms %.3f\\n", rep, rounds, build_ms, reset_ms, launch_ms, build_ms + us(ts));',
        'printf("REP %d rounds %d build_ms %.3f reset_ms %.3f launch_ms %.3f total_ms %.3f strag_n %d strag_ms %.3f\\n", rep, rounds, build_ms, reset_ms, launch_ms, build_ms + us(ts), strag_n, strag_ms);')
open(S + '/hostCode.cpp', 'w').write(h)
env = dict(os.environ); env['PATH'] = HOME + '/opt/cuda-12.8/bin:' + env['PATH']; env.setdefault('CUDACXX', HOME + '/opt/cuda-12.8/bin/nvcc')
cm = ['cmake', '-S', D, '-B', D + '/build', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_COMPILER=' + HOME + '/thirdparty/div1/cxx.sh', '-DOptiX_INSTALL_DIR=' + HOME + '/optix_sdk', '-DOptiX_ROOT_DIR=' + HOME + '/optix_sdk']
for cmd, log in ((cm, 'cmake.log'), (['make', '-C', D + '/build', '-j16', 'sample03-trueknn'], 'make.log')):
    with open(D + '/' + log, 'x') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
exe = subprocess.run(['find', D + '/build', '-name', 'sample03-trueknn', '-type', 'f'], capture_output=True, text=True, check=True).stdout.split()
os.makedirs(D + '/bin'); shutil.copy(exe[0], D + '/bin/strag')
print('built', D + '/bin/strag')

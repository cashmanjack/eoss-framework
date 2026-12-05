"""Four builds of our TrueKNN port (third party, /var/tmp/cashman3_tk/tkdir, built there by ttu/bench/Dir_2/build.sh), ray +x, in /var/tmp/cashman3_tk/tkfix:
probe_orig, probe_fix (port as is, clock probes in), clean_orig, clean_fix (probes compiled out, for timing).
Fix = one statement after the trace: the query stays active until its Kth distance is within the round's radius.
Host additions (all builds share one host source): TK_STOP = file for the round each query stopped in; TK_REP = n repeats the whole search n times in one
process and times each (build, frame buffer reset, launches, total), with no probe copies or prints. Third party code is edited only in /dev/shm."""
import os, shutil, subprocess
SRC = '/var/tmp/cashman3_tk/tkdir'; D = '/var/tmp/cashman3_tk/tkfix'; HOME = os.path.expanduser('~')


def sub(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


def host(s):
    s = sub(s, '  auto start = std::chrono::steady_clock::now();\n\n  auto round_start',
            '''  const int tkrep = getenv("TK_REP") ? atoi(getenv("TK_REP")) : 0; const float r0 = radius;
  std::vector<unsigned char> stopR(Spheres.size(), 0);
  auto us = [](std::chrono::steady_clock::time_point a) { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - a).count() / 1000.0; };
  for (int rep = 0; tkrep && rep <= tkrep; ++rep) {   // repeat 0 is the warm up
    radius = r0; owlGeomSet1f(SpheresGeom, "rad", radius); owlParamsSet1f(lp, "distRadius", radius);
    cudaDeviceSynchronize(); auto tb = std::chrono::steady_clock::now();
    owlGroupBuildAccel(spheresGroup); owlGroupBuildAccel(world); cudaDeviceSynchronize(); const double build_ms = us(tb);
    owlBuildSBT(context); cudaDeviceSynchronize();
    auto ts = std::chrono::steady_clock::now();
    cudaMemcpy((void *)owlBufferGetPointer(frameBuffer, 0), neighbors.data(), neighbors.size() * sizeof(Neigh), cudaMemcpyHostToDevice); cudaDeviceSynchronize(); const double reset_ms = us(ts);
    double launch_ms = 0; int rounds = 0; bool done = false;
    while (!done) {
      ++rounds; auto tl = std::chrono::steady_clock::now(); owlLaunch2D(rayGen, fbSize.x, fbSize.y, lp); cudaDeviceSynchronize(); launch_ms += us(tl);
      cudaMemcpy(fbHost.data(), owlBufferGetPointer(frameBuffer, 0), fbHost.size() * sizeof(Neigh), cudaMemcpyDeviceToHost);
      done = true;
      for (size_t j = 0; j < Spheres.size(); j++) if (fbHost[j * knn].numNeighbors > 0) { done = false; radius *= 2; owlGeomSet1f(SpheresGeom, "rad", radius); owlParamsSet1f(lp, "distRadius", radius); owlGroupRefitAccel(spheresGroup); owlGroupRefitAccel(world); break; }
      if (rounds > 40) return 6;
    }
    printf("REP %d rounds %d build_ms %.3f reset_ms %.3f launch_ms %.3f total_ms %.3f\\n", rep, rounds, build_ms, reset_ms, launch_ms, build_ms + us(ts)); fflush(stdout);
  }
  if (tkrep && getenv("TK_FB")) { FILE *fo_ = fopen(getenv("TK_FB"), "wbx"); if (!fo_ || fwrite(fbHost.data(), sizeof(Neigh), fbHost.size(), fo_) != fbHost.size()) return 5; fclose(fo_); }   // last repeat
  if (tkrep) { owlContextDestroy(context); return 0; }

  auto start = std::chrono::steady_clock::now();

  auto round_start''')
    s = sub(s, '    foundKNN = 1;\n    /* Counting', '    for (size_t j = 0; j < Spheres.size(); j++) if (!stopR[j] && fb[j * knn].numNeighbors <= 0) stopR[j] = (unsigned char)numRounds;\n\n    foundKNN = 1;\n    /* Counting')
    s = sub(s, '    // Time per round\n', '    if (foundKNN && getenv("TK_STOP")) { FILE *so_ = fopen(getenv("TK_STOP"), "wbx"); if (!so_ || fwrite(stopR.data(), 1, stopR.size(), so_) != stopR.size()) return 5; fclose(so_); }\n\n    // Time per round\n')
    return s


FIX = '''		owl::traceRay(self.world, ray, color);
		CB_RG(optixLaunchParams.cbk, 10, 0)
		// fix: stop only when K neighbors are listed and the Kth is within this round's radius
		optixLaunchParams.frameBuffer[xID * knn].numNeighbors = optixLaunchParams.frameBuffer[xID * knn + knn - 1].dist <= optixLaunchParams.distRadius ? 0 : 1;
'''
NOPROBE = '''#pragma once
#define CB_BEGIN(p)
#define CB_END(p, f)
#define CB_RG(p, slot, ismin)
'''
NOLH = '''#pragma once
#define LH_STRIDE 136
#if defined(__CUDACC__)
struct LHE { int unused; };
__device__ __forceinline__ LHE lh_enter(unsigned long long *) { return LHE{0}; }
__device__ __forceinline__ void lh_exit(unsigned long long *, unsigned, const LHE &) {}
__device__ __forceinline__ void lh_rg_start(unsigned long long *, unsigned) {}
__device__ __forceinline__ void lh_rg_end(unsigned long long *, unsigned) {}
#endif
'''
env = dict(os.environ); env['PATH'] = HOME + '/opt/cuda-12.8/bin:' + env['PATH']; env.setdefault('CUDACXX', HOME + '/opt/cuda-12.8/bin/nvcc')
for name in ('probe_orig', 'probe_fix', 'clean_orig', 'clean_fix'):
    T = D + '/' + name; os.makedirs(T)                     # refuses to reuse a build directory
    shutil.copy(SRC + '/CMakeLists.txt', T); shutil.copytree(SRC + '/src', T + '/src'); os.symlink(SRC + '/owl', T + '/owl')
    S = T + '/src/s03-trueknn'
    h = open(S + '/hostCode.cpp').read(); open(S + '/hostCode.cpp', 'w').write(host(h))
    d = '#define TKDIR 0\n' + open(S + '/deviceCode.cu.in').read()
    if name.endswith('fix'):
        d = sub(d, '		owl::traceRay(self.world, ray, color);\n		CB_RG(optixLaunchParams.cbk, 10, 0)\n', FIX)
    open(S + '/deviceCode.cu', 'w').write(d)
    if name.startswith('clean'):
        open(S + '/cbclk.h', 'w').write(NOPROBE); open(S + '/lanehist.h', 'w').write(NOLH)
    cm = ['cmake', '-S', T, '-B', T + '/build', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_COMPILER=' + HOME + '/thirdparty/div1/cxx.sh', '-DOptiX_INSTALL_DIR=' + HOME + '/optix_sdk', '-DOptiX_ROOT_DIR=' + HOME + '/optix_sdk']
    for cmd, log in ((cm, 'cmake.log'), (['make', '-C', T + '/build', '-j16', 'sample03-trueknn'], 'make.log')):
        with open(T + '/' + log, 'x') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
    exe = subprocess.run(['find', T + '/build', '-name', 'sample03-trueknn', '-type', 'f'], capture_output=True, text=True, check=True).stdout.split()
    os.makedirs(D + '/bin', exist_ok=True); shutil.copy(exe[0], D + '/bin/' + name)
    print('built', name, flush=True)

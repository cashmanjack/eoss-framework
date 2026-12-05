"""Three builds of RTNN from ~/rtnn (upstream plus its three build compatibility edits; the original is not touched) under /dev/shm/rtnnfix:
base: + a CUDA event timer around the search launch and an output check printed AFTER all timers; once: base + output buffers (device and pinned host) allocated once and reused;
fast: base + OPTIX_BUILD_FLAG_PREFER_FAST_TRACE. usage: python3 make.py (CPU only)."""
import os, shutil, subprocess, sys
H = os.path.expanduser('~'); TOP = '/dev/shm/rtnnfix'


def sub(path, a, b):
    s = open(path).read(); assert s.count(a) == 1, (path, a, s.count(a)); open(path, 'w').write(s.replace(a, b))


CHECK = r'''    if (getenv("RTNN_CHECK")) {
      unsigned long long cnt = 0, full = 0, hc = 0, hs = 0, bad = 0, nq = 0;
      auto mix = [](unsigned long long x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return x ^ (x >> 31); };
      auto key = [&](const float3& p) { unsigned u[3]; memcpy(u, &p, 12); return mix(u[0] ^ mix(u[1] ^ mix(u[2]))); };
      for (int b = 0; b < state.numOfBatches; b++) {
        for (unsigned q = 0; q < state.numActQueries[b]; q++) {
          const float3 Q = state.h_actQs[b][q]; const unsigned int* r = static_cast<unsigned int*>(state.h_res[b]) + (size_t)q * state.knn;
          unsigned n = 0; unsigned long long set = 0;
          for (unsigned k = 0; k < state.knn; k++) { if (r[k] == UINT_MAX) break; const float3 P = state.h_points[r[k]]; const float dx = P.x - Q.x, dy = P.y - Q.y, dz = P.z - Q.z;
            if (dx * dx + dy * dy + dz * dz > state.gRadius * state.gRadius * 1.000001f) bad++; set += key(P); n++; }
          nq++; cnt += n; full += n == state.knn; const unsigned long long kq = key(Q); hc += mix(kq ^ n); if (n < state.knn) hs += mix(kq ^ set);
        }
      }
      printf("CHECK queries %llu neighbours %llu full %llu outside %llu counthash %llu sethash %llu\n", nq, cnt, full, bad, hc, hs); fflush(stdout);
    }
    if(state.sanCheck && !getenv("RTNN_CHECK")) sanityCheck(state);   // check runs pass -c 1 only so that the host copies of the queries exist'''

ONCE = '''      // both output buffers allocated at the first search and reused: device at the largest batch, pinned host as one block holding every batch
      static unsigned int *d_once = nullptr, *h_once = nullptr; static size_t h_off = 0;
      if (!d_once) { size_t mx = 0, tot = 0; for (int b = 0; b < state.numOfBatches; b++) { const size_t m = (size_t)state.numActQueries[b] * state.knn; if (m > mx) mx = m; tot += m; }
        CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_once), mx * sizeof(unsigned int)) ); state.d_pointers.insert((void*)d_once);
        cudaMallocHost(reinterpret_cast<void**>(&h_once), tot * sizeof(unsigned int)); }
      output_buffer = thrust::device_pointer_cast(d_once);
      // unused slots'''

LAUNCH_END = '        1           // launch depth\n    ) );\n'


def common(d):
    n = d + '/src/optixNSearch/'
    s = open(n + 'sort.cpp').read(); open(n + 'sort.cpp', 'w').write('#include <thrust/host_vector.h>\n' + s)   # compatibility (CUDA 12.8), all three builds
    sub(n + 'geometry.cu', '#include "helpers.h"\n', '#include "helpers.h"\n__device__ __forceinline__ float uint_as_float(unsigned int x) { return __uint_as_float(x); }\n__device__ __forceinline__ unsigned int float_as_uint(float x) { return __float_as_uint(x); }\n')   # compatibility, all three builds
    sub(n + 'optix.cpp', '    OPTIX_CHECK( optixLaunch(\n        state.pipeline[batch_id],',
        '    if (!g_ev0) { CUDA_CHECK( cudaEventCreate(&g_ev0) ); CUDA_CHECK( cudaEventCreate(&g_ev1) ); }\n    CUDA_CHECK( cudaEventRecord(g_ev0, state.stream[batch_id]) );\n    OPTIX_CHECK( optixLaunch(\n        state.pipeline[batch_id],')
    sub(n + 'optix.cpp', LAUNCH_END, LAUNCH_END + '    CUDA_CHECK( cudaEventRecord(g_ev1, state.stream[batch_id]) );\n')
    sub(n + 'optix.cpp', 'void launchSubframe( unsigned int* output_buffer', 'cudaEvent_t g_ev0 = nullptr, g_ev1 = nullptr;\n\nvoid launchSubframe( unsigned int* output_buffer')
    sub(n + 'search.cpp', '#include "func.h"\n', '#include "func.h"\n#include <cstdio>\nextern cudaEvent_t g_ev0, g_ev1;\n')
    sync = '      launchSubframe( thrust::raw_pointer_cast(output_buffer), state, batch_id );\n      OMIT_ON_E2EMSR( CUDA_CHECK( cudaStreamSynchronize( state.stream[batch_id] ) ) );\n    Timing::stopTiming(true);\n'
    sub(n + 'search.cpp', sync, sync + '    if (state.msr == 0) { float ms; CUDA_CHECK( cudaEventElapsedTime(&ms, g_ev0, g_ev1) ); printf("KERNEL search %u ms %.4f\\n", numQueries, ms); }\n')
    sub(n + 'main.cpp', '    if(state.sanCheck) sanityCheck(state);', CHECK)


def once(d):
    n = d + '/src/optixNSearch/'
    sub(n + 'search.cpp', '      allocThrustDevicePtr(&output_buffer, numQueries * state.params.limit, &state.d_pointers);\n      // unused slots', ONCE)
    sub(n + 'search.cpp', '      cudaMallocHost(reinterpret_cast<void**>(&data), numQueries * state.params.limit * sizeof(unsigned int));\n', '      data = h_once + h_off; h_off += (size_t)numQueries * state.params.limit;\n')
    sub(n + 'optix.cpp', 'CUDA_CHECK( cudaFreeHost(state.h_res[i] ) );', '/* one pinned block for all batches: left to process exit */')


def fast(d):
    sub(d + '/src/optixNSearch/optix.cpp', 'OPTIX_BUILD_FLAG_ALLOW_COMPACTION,  // buildFlags', 'OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE,  // buildFlags')


if __name__ == '__main__':
    for name, mods in (('base', []), ('once', [once]), ('fast', [fast])):
        d = '%s/%s' % (TOP, name); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        shutil.copytree(H + '/rtnn/include', d + '/include'); shutil.copytree(H + '/rtnn/src', d + '/src', ignore=shutil.ignore_patterns('build'))
        for f in [common] + mods: f(d)
        b = d + '/build'; os.makedirs(b)
        env = dict(os.environ, PATH=H + '/opt/cuda-12.8/bin:' + os.environ['PATH'])
        for c in (['cmake', d + '/src', '-DCMAKE_BUILD_TYPE=Release', '-DKNN=50', '-DCUDA_TOOLKIT_ROOT_DIR=' + H + '/opt/cuda-12.8', '-DCMAKE_CXX_COMPILER=' + H + '/thirdparty/div1/cxx.sh', '-DOptiX_INSTALL_DIR=' + d], ['make', '-j16']):
            p = subprocess.run(c, cwd=b, env=env, capture_output=True, text=True)
            if p.returncode: sys.exit(name + ' build failed\n' + p.stdout[-3000:] + p.stderr[-3000:])
        print(name, 'built', os.path.exists(b + '/bin/optixNSearch'), flush=True)

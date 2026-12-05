"""Our growing radius kNN OptiX program from its original sources (~/knn, no probe code), as variants. CPU only.   make_knn.py DEST VARIANT
Every variant has the three fixes it needs to run (context before OptiX, GAS kept alive, hitT 0). 'fresh' resets the heaps every round (the reference program).
    full     fixes + fresh heaps                       nofresh  the fixes only (heaps reused by launch index, as first written)
    dirz     full with the ray along +z                reg      full with the register heap any hit program (F138, ttu/bench/Knn_3/knn_anyhit_reg.diff)
All write each round's heaps when KNNHEAP=prefix is set, and with REPEAT=n launch every round n times (heaps reset before each) with a CUDA event time per launch."""
import os, shutil, subprocess, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
SRC = os.path.expanduser('~/knn')


def sub(path, old, new):
    t = open(path).read(); assert t.count(old) == 1, (path, old, t.count(old)); open(path, 'w').write(t.replace(old, new))


def make(dest, variant):
    assert variant in ('full', 'nofresh', 'dirz', 'reg')
    os.makedirs(dest, exist_ok=True)
    for f in ('knn_device.cu', 'knn_host.cu'): shutil.copy(os.path.join(SRC, f), dest)
    shutil.copy(os.path.join(ROOT, 'ttu', 'bench', 'Knn_3', 'aabb.cu'), dest)
    d, h = dest + '/knn_device.cu', dest + '/knn_host.cu'
    if variant == 'reg': subprocess.run(['patch', '-s', d, os.path.join(ROOT, 'ttu', 'bench', 'Knn_3', 'knn_anyhit_reg.diff')], check=True)
    sub(d, 'optixReportIntersection(1e-6f, 0u);', 'optixReportIntersection(0.0f, 0u);')
    if variant == 'dirz': sub(d, 'float3 direction = make_float3(1.0f, 0.0f, 0.0f);', 'float3 direction = make_float3(0.0f, 0.0f, 1.0f);')
    sub(h, '    OPTIX_CHECK(optixInit());', '    CUDA_CHECK(cudaFree(0));\n    OPTIX_CHECK(optixInit());')
    sub(h, '        cudaFree(d_temp);\n        cudaFree(d_output);', '        cudaFree(d_temp);')
    if variant != 'nofresh':
        sub(h, '        LaunchParams* d_params;\n', '        for (int i = 0; i < num_active; i++) for (int j = 0; j < two_K; j += 2) { h_init[(size_t)i * two_K + j] = 0xFFFFFFFF; h_init[(size_t)i * two_K + j + 1] = 0x7f7fffff; }\n        CUDA_CHECK(cudaMemcpy(d_heap, h_init.data(), (size_t)num_active * two_K * sizeof(unsigned int), cudaMemcpyHostToDevice));\n        LaunchParams* d_params;\n')
    sub(h, '        OPTIX_CHECK(optixLaunch(pipeline, stream, (CUdeviceptr)d_params, sizeof(LaunchParams), &sbt, num_active, 1, 1));\n        cudaStreamSynchronize(stream);\n', '''        {
            const int reps = getenv("REPEAT") ? atoi(getenv("REPEAT")) : 1; cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int rep = 0; rep < reps; ++rep) {
                if (rep) CUDA_CHECK(cudaMemcpy(d_heap, h_init.data(), (size_t)num_active * two_K * sizeof(unsigned int), cudaMemcpyHostToDevice));
                cudaStreamSynchronize(stream); cudaEventRecord(ev0, stream);
                OPTIX_CHECK(optixLaunch(pipeline, stream, (CUdeviceptr)d_params, sizeof(LaunchParams), &sbt, num_active, 1, 1));
                cudaEventRecord(ev1, stream); cudaStreamSynchronize(stream);
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1); if (getenv("REPEAT")) printf("T round %d rep %d active %d ms %.5f\\n", round, rep, num_active, ms);
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
''')
    sub(h, '        std::vector<int> next_active;\n', '''        if (getenv("KNNHEAP")) {   // radius, active count, active query ids, the heaps (id, distance bits) of this round
            std::vector<unsigned> hh((size_t)num_active * two_K); CUDA_CHECK(cudaMemcpy(hh.data(), d_heap, hh.size() * 4, cudaMemcpyDeviceToHost));
            std::string fn = std::string(getenv("KNNHEAP")) + "_r" + std::to_string(round) + ".bin"; FILE* f = fopen(fn.c_str(), "wbx"); if (!f) { std::cerr << "cannot create " << fn << "\\n"; return 2; }
            const float rr = current_radius; fwrite(&rr, 4, 1, f); fwrite(&num_active, 4, 1, f); fwrite(active_indices.data(), 4, num_active, f); fwrite(hh.data(), 4, hh.size(), f); fclose(f);
        }
        std::vector<int> next_active;
''')
    if '#include <cstdio>' not in open(h).read(): sub(h, '#include <iostream>', '#include <cstdio>\n#include <iostream>')
    env = dict(os.environ, PATH=os.path.expanduser('~/opt/cuda-12.8/bin') + ':' + os.environ['PATH'])
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-arch=sm_89', '--use_fast_math', '-ptx', inc, '-o', 'knn.ptx', 'knn_device.cu'], cwd=dest, env=env, check=True, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', 'knn_host', 'knn_host.cu', 'aabb.cu', '-lcuda'], cwd=dest, env=env, check=True, capture_output=True)
    return dest


if __name__ == '__main__':
    print(make(sys.argv[1], sys.argv[2]))

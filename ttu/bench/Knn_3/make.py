"""Our growing radius kNN OptiX program (~/knn, our own code) as variants. CPU only.   make.py DEST VARIANT
    asis       the sources unchanged (only aabb.cu added: the sources alone do not link)
    written    asis plus the three fixes it needs to run (context before OptiX, hitT 0, GAS kept alive); heaps NOT reset, as the driver was written; dumps each round's heaps (KNNHEAP=prefix)
    fixed      the three fixes, heaps reset every round, stop only when 16 were offered AND the 16th distance is within the radius, whole search timing (E2E=reps, LISTS=file)
    fixedreg   fixed with the register heap any hit program (F138, knn_anyhit_reg.diff)
    fixedgu, fixedreggu   fixedg / fixedregg with rays built on the GPU and no host to device copy above 64 KB inside a round (the same change as ours)
    fixedgub, fixedreggub   fixedgu / fixedreggu with the tree buffers made once (one temporary buffer, one tree buffer per round, kept across searches)
    fixedn, fixedregn  fixed / fixedreg without the 15 round cap: run until every query finishes (blind row R2, RULE.md revision 2.13)
    fixedg, fixedregg   fixed / fixedreg with our host changes (pack.cu): per round one status word per active query is downloaded, the final lists once. Device program unchanged."""
import os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.expanduser('~/knn')


def sub(path, old, new):
    t = open(path).read(); assert t.count(old) == 1, (path, old, t.count(old)); open(path, 'w').write(t.replace(old, new))


DUMP = '''        if (getenv("KNNHEAP")) {   // radius, active count, active query ids, the heaps (id, distance bits) of this round
            std::vector<unsigned> hh((size_t)num_active * two_K); CUDA_CHECK(cudaMemcpy(hh.data(), d_heap, hh.size() * 4, cudaMemcpyDeviceToHost));
            std::string fn = std::string(getenv("KNNHEAP")) + "_r" + std::to_string(round) + ".bin"; FILE* f = fopen(fn.c_str(), "wbx"); if (!f) { std::cerr << "cannot create " << fn << "\\n"; return 2; }
            const float rr = current_radius; fwrite(&rr, 4, 1, f); fwrite(&num_active, 4, 1, f); fwrite(active_indices.data(), 4, num_active, f); fwrite(hh.data(), 4, hh.size(), f); fclose(f);
        }
        std::vector<int> next_active;
'''


def e2e(h):
    """Whole search E2E times in one process, phases by wall clock with the stream synchronized at each boundary. Heaps are reset by a device copy of a template; each
    round's heaps are copied to the host (the driver as written never returns its lists)."""
    sub(h, '    auto t_search = std::chrono::steady_clock::now();\n    \n    std::vector<int> active_indices(num_queries);\n', '''    auto t_search = std::chrono::steady_clock::now();
    const int e2e_reps = getenv("E2E") ? atoi(getenv("E2E")) : 1;
    unsigned int* d_heap0; CUDA_CHECK(cudaMalloc(&d_heap0, (size_t)num_queries * two_K * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy(d_heap0, h_init.data(), h_init.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
    std::vector<unsigned> res((size_t)num_queries * two_K), hh((size_t)num_queries * two_K);
    std::vector<int> active_indices;
    for (int rep = 0; rep < e2e_reps; rep++) {
    CUDA_CHECK(cudaDeviceSynchronize());
    double ph[5] = {0}; const auto tstart = std::chrono::steady_clock::now(); auto tp = tstart;
    auto lap = [&](int k) { const auto t = std::chrono::steady_clock::now(); ph[k] += std::chrono::duration<double, std::milli>(t - tp).count(); tp = t; };
    active_indices.resize(num_queries);
''')
    sub(h, '        launch_params.handle = build_bvh(current_radius);\n', '        lap(4);\n        launch_params.handle = build_bvh(current_radius);\n        cudaStreamSynchronize(stream); lap(0);\n        CUDA_CHECK(cudaMemcpyAsync(d_heap, d_heap0, (size_t)num_active * two_K * sizeof(unsigned int), cudaMemcpyDeviceToDevice, stream));\n')
    sub(h, '        OPTIX_CHECK(optixLaunch(pipeline, stream, (CUdeviceptr)d_params, sizeof(LaunchParams), &sbt, num_active, 1, 1));\n        cudaStreamSynchronize(stream);\n', '        cudaStreamSynchronize(stream); lap(1);\n        OPTIX_CHECK(optixLaunch(pipeline, stream, (CUdeviceptr)d_params, sizeof(LaunchParams), &sbt, num_active, 1, 1));\n        cudaStreamSynchronize(stream); lap(2);\n')
    sub(h, '        std::vector<int> next_active;\n', '        CUDA_CHECK(cudaMemcpy(hh.data(), d_heap, (size_t)num_active * two_K * sizeof(unsigned int), cudaMemcpyDeviceToHost));\n        lap(3);\n        std::vector<int> next_active;\n')
    sub(h, '            if (h_counts[i] < (unsigned int)K) {\n                next_active.push_back(active_indices[i]);\n            }\n', '''            const bool more = h_counts[i] < (unsigned int)K;
            if (more) next_active.push_back(active_indices[i]);
            if (!more || round == 15) memcpy(&res[(size_t)active_indices[i] * two_K], &hh[(size_t)i * two_K], (size_t)two_K * 4);
''')
    sub(h, '        std::cout << "[Round " << round', '        if (!getenv("E2E")) std::cout << "[Round " << round')
    sub(h, '    auto t_end = std::chrono::steady_clock::now();\n', '''    lap(4);
    printf("E2E rep %d rounds %d left %zu total %.6f tree_build %.6f prep_upload %.6f search_launch %.6f download %.6f host %.6f\\n", rep, round, active_indices.size(),
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tstart).count(), ph[0], ph[1], ph[2], ph[3], ph[4]);
    current_radius = initial_radius; round = 0;
    }
    if (getenv("LISTS")) { FILE* f = fopen(getenv("LISTS"), "wbx"); if (!f) { std::cerr << "cannot create lists\\n"; return 2; } fwrite(res.data(), 4, res.size(), f); fclose(f); }
    auto t_end = std::chrono::steady_clock::now();
''')


def hostg(h):
    """On top of e2e(): the host path of our kNN (rtnn_e2e.h). The heap and count downloads per round are replaced by pack_lists and one status word per active query."""
    sub(h, 'int main(int argc, char** argv) {', '__global__ void pack_lists(const unsigned*, const unsigned*, const int*, unsigned*, unsigned*, int, int, unsigned, int);\n\nint main(int argc, char** argv) {')
    sub(h, '    std::vector<unsigned> res((size_t)num_queries * two_K), hh((size_t)num_queries * two_K);\n', '''    std::vector<unsigned> res((size_t)num_queries * two_K), stat(num_queries);
    int* d_act; unsigned int *d_stat, *d_res;
    CUDA_CHECK(cudaMalloc(&d_act, (size_t)num_queries * 4)); CUDA_CHECK(cudaMalloc(&d_stat, (size_t)num_queries * 4)); CUDA_CHECK(cudaMalloc(&d_res, (size_t)num_queries * two_K * 4));
''')
    sub(h, '    active_indices.resize(num_queries);\n', '    active_indices.resize(num_queries);\n    CUDA_CHECK(cudaMemsetAsync(d_res, 0xff, (size_t)num_queries * two_K * 4, stream));\n')
    sub(h, '        launch_params.rays = d_rays;\n', '        CUDA_CHECK(cudaMemcpyAsync(d_act, active_indices.data(), (size_t)num_active * 4, cudaMemcpyHostToDevice, stream));\n        launch_params.rays = d_rays;\n')
    sub(h, '''        std::vector<unsigned int> h_counts(num_active);
        CUDA_CHECK(cudaMemcpyAsync(h_counts.data(), d_counts, num_active * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
        cudaStreamSynchronize(stream);
''', '''        pack_lists<<<(num_active + 255) / 256, 256, 0, stream>>>(d_counts, d_heap, d_act, d_stat, d_res, num_active, two_K, (unsigned)K, round == 15); CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(stat.data(), d_stat, (size_t)num_active * 4, cudaMemcpyDeviceToHost, stream));
        cudaStreamSynchronize(stream);
''')
    sub(h, '        CUDA_CHECK(cudaMemcpy(hh.data(), d_heap, (size_t)num_active * two_K * sizeof(unsigned int), cudaMemcpyDeviceToHost));\n', '')
    sub(h, '''            const bool more = h_counts[i] < (unsigned int)K;
            if (more) next_active.push_back(active_indices[i]);
            if (!more || round == 15) memcpy(&res[(size_t)active_indices[i] * two_K], &hh[(size_t)i * two_K], (size_t)two_K * 4);
''', '''            if (!(stat[i] & 1u)) next_active.push_back(active_indices[i]);
''')
    sub(h, '''    lap(4);
    printf("E2E rep''', '''    lap(4);
    CUDA_CHECK(cudaMemcpy(res.data(), d_res, (size_t)num_queries * two_K * 4, cudaMemcpyDeviceToHost));
    lap(3);
    printf("E2E rep''')


def hostu(h):
    """On top of hostg(): the change ours got for the per round copy cost. Queries copied once per search, rays gathered on the GPU, active ids copied in 64 KB pieces."""
    sub(h, 'int main(int argc, char** argv) {', '''__global__ void gather_rays(const float4*, const int*, float4*, float, int);
static void copy64(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    for (size_t o = 0; o < bytes; o += 65536) CUDA_CHECK(cudaMemcpyAsync((char*)dst + o, (const char*)src + o, bytes - o < 65536 ? bytes - o : 65536, cudaMemcpyHostToDevice, s));
}

int main(int argc, char** argv) {''')
    sub(h, '    std::vector<unsigned> res((size_t)num_queries * two_K), stat(num_queries);\n', '    std::vector<unsigned> res((size_t)num_queries * two_K), stat(num_queries);\n    float4* d_q; CUDA_CHECK(cudaMalloc(&d_q, (size_t)num_queries * 16));\n')
    sub(h, '    active_indices.resize(num_queries);\n', '    active_indices.resize(num_queries);\n    copy64(d_q, queries.data(), (size_t)num_queries * 16, stream);\n')
    sub(h, '''        std::vector<float4> h_rays(num_active);
        for (int i = 0; i < num_active; i++) {
            int qi = active_indices[i];
            h_rays[i] = {queries[qi].x, queries[qi].y, queries[qi].z, current_radius};
        }
        CUDA_CHECK(cudaMemcpyAsync(d_rays, h_rays.data(), num_active * sizeof(float4), cudaMemcpyHostToDevice, stream));
''', '''        copy64(d_act, active_indices.data(), (size_t)num_active * 4, stream);
        gather_rays<<<(num_active + 255) / 256, 256, 0, stream>>>(d_q, d_act, d_rays, current_radius, num_active); CUDA_CHECK(cudaGetLastError());
''')
    sub(h, '        CUDA_CHECK(cudaMemcpyAsync(d_act, active_indices.data(), (size_t)num_active * 4, cudaMemcpyHostToDevice, stream));\n', '')


def hostb(h):
    """On top of hostu(): the tree buffers are made once, as ours (rtnn_e2e.h): one temporary buffer and one tree buffer per round, made at first use (the discarded first search)."""
    sub(h, '    auto build_bvh = [&](float radius) {\n', """    void* s_temp = nullptr; size_t s_temp_bytes = 0, s_out_bytes = 0; std::vector<void*> s_out; int slot = 0;
    auto build_bvh = [&](float radius) {
""")
    sub(h, """        CUDA_CHECK(cudaMalloc(&d_temp, gasBufferSizes.tempSizeInBytes));
        CUDA_CHECK(cudaMalloc(&d_output, gasBufferSizes.outputSizeInBytes));
""", """        if (!s_temp) { CUDA_CHECK(cudaMalloc(&s_temp, gasBufferSizes.tempSizeInBytes)); s_temp_bytes = gasBufferSizes.tempSizeInBytes; s_out_bytes = gasBufferSizes.outputSizeInBytes; }
        if (gasBufferSizes.tempSizeInBytes != s_temp_bytes || gasBufferSizes.outputSizeInBytes != s_out_bytes) { std::cerr << "tree buffer sizes changed\\n"; exit(2); }
        if ((int)s_out.size() < slot) { void* p; CUDA_CHECK(cudaMalloc(&p, s_out_bytes)); s_out.push_back(p); }
        d_temp = s_temp; d_output = s_out[slot - 1];
""")
    sub(h, '        cudaFree(d_temp);\n', '')
    sub(h, '        launch_params.handle = build_bvh(current_radius);\n', '        slot = round;\n        launch_params.handle = build_bvh(current_radius);\n')


def make(dest, variant):
    assert variant in ('asis', 'written', 'fixed', 'fixedreg', 'fixedg', 'fixedregg', 'fixedgu', 'fixedreggu', 'fixedgub', 'fixedreggub', 'fixedn', 'fixedregn')
    os.makedirs(dest, exist_ok=True)
    for f in ('knn_device.cu', 'knn_host.cu'): shutil.copy(os.path.join(SRC, f), dest)
    shutil.copy(os.path.join(HERE, 'aabb.cu'), dest)
    d, h = dest + '/knn_device.cu', dest + '/knn_host.cu'
    if variant.startswith('fixedreg'): subprocess.run(['patch', '-s', d, os.path.join(HERE, 'knn_anyhit_reg.diff')], check=True)
    if variant != 'asis':
        sub(d, 'optixReportIntersection(1e-6f, 0u);', 'optixReportIntersection(0.0f, 0u);')
        sub(h, '    OPTIX_CHECK(optixInit());', '    CUDA_CHECK(cudaFree(0));\n    OPTIX_CHECK(optixInit());')
        sub(h, '        cudaFree(d_temp);\n        cudaFree(d_output);', '        cudaFree(d_temp);')
    if variant == 'written':
        sub(h, '        std::vector<int> next_active;\n', DUMP)
    if variant.startswith('fixed'):
        sub(d, '    params.counts[idx] = count;\n', '    if (count == (unsigned int)params.K && __uint_as_float(heap[params.two_K - 1]) > ray.w * ray.w) count = params.K - 1;   // stop rule\n    params.counts[idx] = count;\n')
        e2e(h)
    if variant.endswith('n') and variant.startswith('fixed'):
        sub(h, 'while (!active_indices.empty() && round < 15) {\n', 'while (!active_indices.empty()) {\n        if (!std::isfinite(current_radius)) { std::cerr << "radius is not finite\\n"; return 2; }\n')
        sub(h, 'if (!more || round == 15) memcpy', 'if (!more) memcpy')
        sub(h, '#include <iostream>', '#include <cmath>\n#include <iostream>')
    extra = []
    if variant.endswith(('g', 'gu', 'gub')):
        hostg(h); hostu(h) if variant.endswith(('gu', 'gub')) else None; hostb(h) if variant.endswith('gub') else None; shutil.copy(os.path.join(HERE, 'pack.cu'), dest); extra = ['pack.cu']
    for inc in ('<cstdio>', '<cstring>'):
        if variant != 'asis' and '#include ' + inc not in open(h).read(): sub(h, '#include <iostream>', '#include %s\n#include <iostream>' % inc)
    env = dict(os.environ, PATH=os.path.expanduser('~/opt/cuda-12.8/bin') + ':' + os.environ['PATH'])
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-arch=sm_89', '--use_fast_math', '-ptx', inc, '-o', 'knn.ptx', 'knn_device.cu'], cwd=dest, env=env, check=True, capture_output=True)
    p = subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', 'knn_host', 'knn_host.cu', 'aabb.cu'] + extra + ['-lcuda'], cwd=dest, env=env, capture_output=True, text=True)
    if p.returncode: sys.exit(p.stderr)
    return dest


if __name__ == '__main__':
    print(make(sys.argv[1], sys.argv[2]))

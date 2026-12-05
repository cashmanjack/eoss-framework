"""A logging copy of our growing radius kNN program (the patched copy with fresh heaps each round, notes/rebuild/overlay/knn): the intersection program also records the id of
every primitive it is called for; the host writes them per round (KNNLOG=prefix, KNNLOG_CAP=n). Nothing else changes. CPU only.   make_log.py DEST"""
import os, shutil, subprocess, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
SRC = os.path.join(ROOT, 'notes', 'rebuild', 'overlay', 'knn')


def sub(path, old, new):
    t = open(path).read(); assert t.count(old) == 1, (path, old, t.count(old)); open(path, 'w').write(t.replace(old, new))


def make(dest):
    os.makedirs(dest, exist_ok=True)
    for f in os.listdir(SRC): shutil.copy(os.path.join(SRC, f), dest)
    for f in ('lanehist.h',):
        if not os.path.exists(os.path.join(dest, f)): shutil.copy(os.path.join(ROOT, 'ttu', 'bench', 'Div_1', f), dest)
    d = dest + '/knn_device.cu'; h = dest + '/knn_host.cu'
    sub(d, '    unsigned nwarps;\n};', '    unsigned nwarps;\n    unsigned* ilog;\n    unsigned* ilog_n;\n    unsigned ilog_cap;\n};')
    sub(d, '    unsigned int prim_id = optixGetPrimitiveIndex();\n    float4 sphere', '    unsigned int prim_id = optixGetPrimitiveIndex();\n    if (params.ilog_n) { const unsigned i = optixGetLaunchIndex().x; const unsigned n = params.ilog_n[i]++; if (n < params.ilog_cap) params.ilog[(size_t)i * params.ilog_cap + n] = prim_id; }\n    float4 sphere')
    sub(h, '    unsigned nwarps;\n};', '    unsigned nwarps;\n    unsigned* ilog;\n    unsigned* ilog_n;\n    unsigned ilog_cap;\n};')
    sub(h, '        LaunchParams* d_params;\n', '''        unsigned *d_il = nullptr, *d_iln = nullptr; const unsigned icap = getenv("KNNLOG_CAP") ? (unsigned)atoi(getenv("KNNLOG_CAP")) : 0u;
        if (getenv("KNNLOG")) { CUDA_CHECK(cudaMalloc(&d_il, (size_t)num_active * icap * 4)); CUDA_CHECK(cudaMalloc(&d_iln, (size_t)num_active * 4)); CUDA_CHECK(cudaMemset(d_iln, 0, (size_t)num_active * 4)); }
        launch_params.ilog = d_il; launch_params.ilog_n = d_iln; launch_params.ilog_cap = icap;
        LaunchParams* d_params;
''')
    sub(h, '        std::vector<int> next_active;\n', '''        if (d_iln) {   // per round file: radius, active count, active query ids, calls per query, then each query's primitive ids in call order
            std::vector<unsigned> n(num_active), il((size_t)num_active * icap); CUDA_CHECK(cudaMemcpy(n.data(), d_iln, (size_t)num_active * 4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(il.data(), d_il, il.size() * 4, cudaMemcpyDeviceToHost));
            std::string fn = std::string(getenv("KNNLOG")) + "_r" + std::to_string(round) + ".bin"; FILE* f = fopen(fn.c_str(), "wbx"); if (!f) { std::cerr << "cannot create " << fn << "\\n"; return 2; }
            const float rr = current_radius; fwrite(&rr, 4, 1, f); fwrite(&num_active, 4, 1, f); fwrite(active_indices.data(), 4, num_active, f); fwrite(n.data(), 4, num_active, f);
            for (int i = 0; i < num_active; i++) { if (n[i] > icap) { std::cerr << "log cap too small: " << n[i] << "\\n"; return 2; } fwrite(&il[(size_t)i * icap], 4, n[i], f); }
            fclose(f); cudaFree(d_il); cudaFree(d_iln);
        }
        std::vector<int> next_active;
''')
    env = dict(os.environ, PATH=os.path.expanduser('~/opt/cuda-12.8/bin') + ':' + os.environ['PATH'])
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-arch=sm_89', '--use_fast_math', '-ptx', inc, '-I.', '-o', 'knn.ptx', 'knn_device.cu'], cwd=dest, env=env, check=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I.', '-o', 'knn_host', 'knn_host.cu', 'aabb.cu', '-lcuda'], cwd=dest, env=env, check=True)
    return dest


if __name__ == '__main__':
    print(make(sys.argv[1]))

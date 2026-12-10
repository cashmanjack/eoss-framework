"""LocOpt_1 tasks 2 and 3 build: MortonOpt_1's host and light kernels, plus scheduled arms for a multi round kernel. Shared files are not edited: generated copies in /dev/shm/locopt.
Scheduled arms (S:...): the base kernel with R rounds per lane (build_patch --outer R, stride = 142 blocks x 32 W lanes) reads ray records at positions gid + round x lanes, so any static
schedule of the sorted rays is a permutation applied in the gather: record p = sorted ray sched[p]. One block per SM (checked placement rule: block b < 71 on SM 2b, else 2(b - 71) + 1),
so blocks t and t + 71 are the two SMs of TPC t.
    S:flat        identity (round r takes the next 142 x 32 W sorted rays; blocks spread over the chip)
    S:pin:K       K slabs of the sorted array; in each slab TPC t takes one contiguous chunk, its two SMs alternating warp by warp
    S:w1          one warp only (<<<1, 32>>>), R rounds, natural order: the hit, miss and exactness check of the build
    loc_build.py host | kernel indc|seqc|basec|p16|p4"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'MortonOpt_1'))
import opt_build as OB  # noqa: E402
from opt_build import sub, S3, VENV, CUDA, ENV, CAP  # noqa: E402

TOP = '/dev/shm/locopt'; SRC = TOP + '/src'; B = TOP + '/b'
OB.SRC, OB.B = SRC, B
ROUNDS = {'p16': (16, 108), 'p4': (4, 430), 'e16': (16, 216)}
BLOCKS = {'e16': 71}   # blocks of the scheduled kernels (default 142); 71 blocks land on the even SMs, one per TPC (block b < 71 on SM 2b)   # kind: (warps per block, rounds per lane)

HELPERS = r'''
__global__ void loc_gather(const Ray8 *rays, const unsigned *idx, const unsigned *sch, unsigned n, unsigned P, unsigned *rec)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= P) return;
    const unsigned j = sch[i]; const Ray8 r = rays[j < n ? idx[j] : n]; uint4 *q = (uint4 *)(rec + 8ull * i);
    q[0] = make_uint4(__float_as_uint(r.o[2]), __float_as_uint(r.tmin), __float_as_uint(r.d[0]), __float_as_uint(r.d[1]));
    q[1] = make_uint4(__float_as_uint(r.d[2]), __float_as_uint(r.tmax), __float_as_uint(r.o[0]), __float_as_uint(r.o[1]));
}
__global__ void loc_scatter(const uint4 *res, const unsigned *idx, const unsigned *sch, unsigned n, unsigned P, uint4 *dst, unsigned *left0)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= P) return;
    const unsigned j = sch[i]; if (j < n) dst[idx[j]] = res[i];
}
'''

ARM = r'''} else if (arm.rfind("S:", 0) == 0) {
            const unsigned R = (unsigned)atoi(env("LOC_R", "0").c_str()), NB = (unsigned)atoi(env("LOC_NB", "142").c_str()), T = 71, LN = NB * BL; const bool w1 = arm == "S:w1", flat = arm == "S:flat"; int K = 0; if (!w1 && !flat && (sscanf(arm.c_str(), "S:pin:%d", &K) != 1 || K < 1)) return 2;
            if (!isbase || !R) return 2; const unsigned long long P = (unsigned long long)R * LN; if (P > MOPT_CAP) { fprintf(stderr, "loc: positions %llu\n", P); return 2; }
            std::vector<unsigned> sch(P, n); unsigned used = 0;
            if (w1) { for (unsigned k = 0; k < R * 32 && k < n; ++k) sch[(size_t)(k / 32) * LN + k % 32] = k; used = std::min(R * 32, n); }
            else if (flat) { if (P < n) return 2; for (unsigned p = 0; p < n; ++p) sch[p] = p; used = n; }
            else {
                const unsigned G = (n + 31) / 32; std::vector<std::vector<unsigned>> q(T);
                for (int s = 0; s < K; ++s) { const unsigned lo = (unsigned)((unsigned long long)G * s / K), hi = (unsigned)((unsigned long long)G * (s + 1) / K);
                    for (unsigned t = 0; t < T; ++t) for (unsigned g_ = lo + (unsigned)((unsigned long long)(hi - lo) * t / T); g_ < lo + (unsigned)((unsigned long long)(hi - lo) * (t + 1) / T); ++g_) q[t].push_back(g_); }
                for (unsigned t = 0; t < T; ++t) for (size_t k = 0; k < q[t].size(); ++k) {
                    const unsigned r = (unsigned)(k / (2 * W)), slot = (unsigned)(k % (2 * W)), blk = t + (slot & 1) * T, w = slot >> 1; if (NB != 142) { fprintf(stderr, "loc: pinned needs 142 blocks\n"); return 2; } if (r >= R) { fprintf(stderr, "loc: rounds\n"); return 2; }
                    for (unsigned l = 0; l < 32; ++l) { const unsigned j = q[t][k] * 32 + l; if (j < n) { sch[(size_t)r * LN + (size_t)blk * BL + 32 * w + l] = j; ++used; } } }
            }
            if (!w1 && used != n) { fprintf(stderr, "loc: schedule covers %u of %u\n", used, n); return 2; }
            unsigned *dsch, *drec; uint4 *dpo; CK(cudaMalloc((void **)&dsch, 4 * P)); CK(cudaMemcpy(dsch, sch.data(), 4 * P, cudaMemcpyHostToDevice));
            CK(cudaMalloc((void **)&drec, (128ull + 8 * P) * 4)); CK(cudaMemcpy(drec, din, 512, cudaMemcpyDeviceToDevice)); CK(cudaMalloc((void **)&dpo, 16 * P)); CK(cudaMemset(dpo, 0x77, 16 * P));
            const int gp = (int)((P + 255) / 256);
            if (w1) { std::vector<unsigned> id(n); for (unsigned i = 0; i < n; ++i) id[i] = i; CK(cudaMemcpy(v1, id.data(), 4ull * n, cudaMemcpyHostToDevice)); }
            for (int r = 0; r <= reps; ++r) {
                stamp(0); if (!w1) { mo_key<<<g, 256>>>(d_rays, n, 0, 10, 0, mlo, minv, k0, v0); size_t z = sort_bytes; CK(cub::DeviceRadixSort::SortPairs(d_tmp, z, k0, k1, v0, v1, (int)n, 14, 30)); }
                stamp(1); loc_gather<<<gp, 256>>>(d_rays, v1, dsch, n, (unsigned)P, drec + 128);
                stamp(2); if (w1) ttu_one<<<1, 32>>>(drec, (unsigned *)dpo); else ttu_one<<<NB, BL>>>(drec, (unsigned *)dpo); CK(cudaGetLastError());
                stamp(3); loc_scatter<<<gp, 256>>>(dpo, v1, dsch, n, (unsigned)P, dres, nullptr);
                stamp(4); CK(cudaEventSynchronize(m[4])); if (r) { e2e.push_back(between(0, 4)); for (int k = 0; k < 4; ++k) st[k].push_back(between(k, k + 1)); } }
            if (w1) {   // the one warp checked here traced rays 0 .. used - 1; the records of the other rays stay unwritten
                std::vector<uint4> o(n); CK(cudaMemcpy(o.data(), dres, 16ull * n, cudaMemcpyDeviceToHost));
                for (unsigned i = 0; i < used; ++i) { const uint4 &x = o[i]; const RefOut &y = ref[i]; const bool hit = x.x == 1; const float t = fabsf(*(const float *)&x.z); if (!x.w) ++unf;
                    if (x.x > 1 || hit != (y.hit != 0)) ++wrong; else if (hit) { if ((x.y & 0x1fffffffu) != y.prim) { if (std::fabs(t - y.t) <= 1e-5f * std::fabs(y.t) + 1e-7f) ++ties; else ++wrong; } else if (t != y.t) ++wrong; } }
                fprintf(jf, "{\"arm\": \"S:w1\", \"checked\": %u}\n", used);
            } else check(dres, nullptr, false, wrong, ties, unf);
            CK(cudaFree(dsch)); CK(cudaFree(drec)); CK(cudaFree(dpo));
            snprintf(extra, sizeof extra, ", \"sort_ms\": %.4f, \"gather_ms\": %.4f, \"trace_ms\": %.4f, \"scatter_ms\": %.4f, \"rounds\": %u", med(st[0]), med(st[1]), med(st[2]), med(st[3]), R); emit(arm);
        } else if (arm == "words") {'''


def host():
    os.makedirs(SRC, exist_ok=True); os.makedirs(B, exist_ok=True)
    ext = open(os.path.join(ROOT, 'ttu', 'bench', 'MortonOpt_1', 'opt_ext.h')).read()
    ext = sub(ext, 'static int opt_main(OptCtx &C)', HELPERS + 'static int opt_main(OptCtx &C)')
    ext = sub(ext, '} else if (arm == "words") {', ARM)
    open(SRC + '/loc_ext.h', 'w').write(ext)
    s = open(S3 + '/setup3.cu').read()
    s = sub(s, '#include <cuda_runtime.h>\n', '#include <cuda_runtime.h>\n#include <cub/device/device_radix_sort.cuh>\n')
    s = sub(s, '\nint main(', '\n#include "loc_ext.h"\n#include "repack.h"\n\nint main(')
    # task 3(a): the GAS buffer is three times the build size (both layouts, so placement is alike); LOC_REPACK=1 rewrites it depth first before anything traverses it
    s = sub(s, 'CK(cudaMalloc((void **)&gas, bs.outputSizeInBytes));', 'CK(cudaMalloc((void **)&gas, 3 * bs.outputSizeInBytes));')
    s = sub(s, '    CK(cudaDeviceSynchronize()); CK(cudaFree((void *)tmp));\n    std::vector<unsigned> gasA', '    CK(cudaDeviceSynchronize()); CK(cudaFree((void *)tmp));\n    if (getenv("LOC_REPACK") && atoi(getenv("LOC_REPACK"))) loc_repack(gas, bs.outputSizeInBytes, 3 * bs.outputSizeInBytes);\n    std::vector<unsigned> gasA')
    a = '    const std::vector<unsigned> &up = ray32 ? cin : in;\n'
    s = sub(s, a, a + '    if (getenv("MOPT_ARMS")) { if (!ray32) { fprintf(stderr, "mopt: needs --ray32\\n"); return 2; } OptCtx oc{cin.data(), pipe, &sbt, prm}; const int rc = opt_main(oc); fprintf(jf, "\\n}\\n"); fclose(jf); return rc; }\n')
    a = 'std::mt19937 g(1234); std::uniform_real_distribution<float> U(-1.f, 1.f);\n        std::vector<Tri> v; v.reserve(n);'
    s = sub(s, a, a.replace('g(1234)', 'g(getenv("MOPT_SEED") ? (unsigned)atoi(getenv("MOPT_SEED")) : 1234u)'))
    s = sub(s, 'if (n < 1 || n > 1 << 23) { fprintf(stderr, "soup:N', 'if (n < 1 || n > 1 << 25) { fprintf(stderr, "soup:N')
    open(SRC + '/loc_host.cu', 'w').write(s)
    inc = ['-I' + os.path.expanduser('~/optix_sdk/include'), '-I' + S3, '-I' + SRC, '-I' + HERE, '-DMOPT_CAP=%d' % CAP]
    subprocess.run([CUDA + '/bin/nvcc', '-O2', '-arch=sm_89'] + inc + ['-o', B + '/opt_host', SRC + '/loc_host.cu', '-lcuda', '-lnvidia-ml'], check=True, env=ENV)
    subprocess.run([CUDA + '/bin/nvcc', '-O2', '-arch=sm_89', '-ptx'] + inc + ['-o', B + '/setup3_dev.ptx', S3 + '/setup3_dev.cu'], check=True, env=ENV)
    if not os.path.exists(B + '/words.txt'):
        with open(B + '/words.txt', 'x') as f: f.write(open('/dev/shm/mopt/b/words.txt').read())


def kernel(kind):
    if kind not in ROUNDS:
        OB.kernel(kind)
        return
    W, R = ROUNDS[kind]
    p = OB.patcher(); env = dict(ENV)
    for k in ('MOPT_IND', 'MOPT_CC', 'MOPT_STRIP', 'MOPT_PF'): env.pop(k, None)
    env.update(MOPT_STRIP='1', MOPT_PF='0', MOPT_CC='1')
    for stage in (0, 1):
        out = OB.kpath(kind, stage)
        cmd = [VENV, p, '--stage', str(stage), '--bin', B + '/opt_host', '--slim', '--remap', '--compact-out', '--regs', '96', '--max-out', '61', '--loop', '32', '--outer', str(R), '--stride', str(BLOCKS.get(kind, 142) * W * 32 * 8),
               '--coal', '--hoist', '--lean-ld', '--ray32', '--out', out]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode: sys.exit(r.stdout + r.stderr)
        c = subprocess.run([VENV, os.path.join(S3, 'check_seq.py'), out], env=env, capture_output=True, text=True)
        if 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, '\n'.join(x for x in c.stdout.splitlines() if 'FAIL' in x)))
        print('built', out, 'check_seq ALL PASS', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'host': host()
    else:
        for k in sys.argv[2:]: kernel(k)

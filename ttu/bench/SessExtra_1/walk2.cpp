// Point query walk of an SM89 custom primitive GAS (format: ttu/bench/BVH_5/gas.py, model/replay/README.md). CPU only.
//   walk GAS.bin QUERIES.f32 (x y z per query)  -> stdout: "NNODES PRIMSUM" then per query "n l q maxpend over3"  (walk2: a pending stack of internal nodes AND leaf slots; maxpend = largest stack after a push; over3 = pops after which more than 3 entries were waiting)
// Node 128 bytes: +1 exponents, +4 float origin, +0x1c first internal child (units of 128 bytes, relative), +0x20 12 slots of 8 bytes xlo xhi ylo yhi zlo zhi ? type;
// type 0 internal, else leaf with (type & 0x3f) primitive records (F519; the older 3 bit reading undercounts crowded slots). Empty: zlo 0xff, zhi 0, byte 6 0, type 0. Header: root offset u64 at 0x20, node count u32 at 0x58.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <cstdlib>
struct Kid { float lo[3], hi[3], u[3]; int32_t node; int32_t prims; };
static std::vector<uint8_t> slurp(const char *p) { FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f); std::vector<uint8_t> d(n); if (fread(d.data(), 1, n, f) != (size_t)n) exit(1); fclose(f); return d; }
int main(int argc, char **argv) {
    std::vector<uint8_t> d = slurp(argv[1]), qb = slurp(argv[2]); const float *Q = (const float *)qb.data(); const float EPS = argc > 3 ? (float)atof(argv[3]) : 0.f; const float FU = argc > 4 ? (float)atof(argv[4]) : 0.f; /* walk2: box test inflated by EPS on every side (hypothesis: the unit rounds boxes outward) */ long nq = qb.size() / 12;
    uint64_t root; uint32_t nn; memcpy(&root, &d[0x20], 8); memcpy(&nn, &d[0x58], 4);
    // decode all reachable nodes once
    std::vector<uint64_t> off{root}; std::vector<Kid> kids; std::vector<int32_t> first{0}; long long primsum = 0;
    for (size_t i = 0; i < off.size(); ++i) {
        uint64_t o = off[i]; if (o + 128 > d.size()) { fprintf(stderr, "node outside file\n"); return 1; }
        float org[3]; memcpy(org, &d[o + 4], 12); int32_t rel; memcpy(&rel, &d[o + 0x1c], 4); int k = 0;
        for (int s = 0; s < 12; ++s) {
            const uint8_t *b = &d[o + 0x20 + 8 * s];
            if (b[4] == 0xff && b[5] == 0 && b[6] == 0 && b[7] == 0) continue;
            Kid K; for (int a = 0; a < 3; ++a) { double u = ldexp(1.0, d[o + 1 + a] - 135); K.u[a] = (float)u; K.lo[a] = (float)(org[a] + b[2 * a] * u); K.hi[a] = (float)(org[a] + (b[2 * a + 1] + 1) * u); }
            if (b[7] == 0) { K.node = (int32_t)off.size(); K.prims = 0; off.push_back(o + 128 * (int64_t)(rel + k)); ++k; }
            else { K.node = -1; K.prims = b[7] & 0x3f; primsum += K.prims; }
            kids.push_back(K);
        }
        first.push_back((int32_t)kids.size());
        if (off.size() > nn) { fprintf(stderr, "more nodes than the header says\n"); return 1; }
    }
    if (off.size() != nn) { fprintf(stderr, "walk reaches %zu nodes, header %u\n", off.size(), nn); return 1; }
    printf("%u %lld\n", nn, primsum);
    std::vector<long> out(nq * 5);
    #pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < nq; ++i) {
        const float *p = &Q[3 * i]; std::vector<int32_t> st{0}; long n = 0, l = 0, q = 0, mx = 0, o3 = 0;   // st: node index, or -(slot index) - 1 for a leaf slot entry
        while (!st.empty()) {
            int32_t v = st.back(); st.pop_back();
            if (v < 0) { const Kid &K = kids[-v - 1]; ++l; q += K.prims; continue; }
            ++n;
            for (int32_t j = first[v]; j < first[v + 1]; ++j) {
                const Kid &K = kids[j];
                if (p[0] < K.lo[0] - EPS - FU * K.u[0] || p[0] > K.hi[0] + EPS + FU * K.u[0] || p[1] < K.lo[1] - EPS - FU * K.u[1] || p[1] > K.hi[1] + EPS + FU * K.u[1] || p[2] < K.lo[2] - EPS - FU * K.u[2] || p[2] > K.hi[2] + EPS + FU * K.u[2]) continue;
                if (K.node >= 0) st.push_back(K.node); else st.push_back(-j - 1);
            }
            if ((long)st.size() > mx) mx = st.size();
            if (st.size() > 3) ++o3;
        }
        out[5 * i] = n; out[5 * i + 1] = l; out[5 * i + 2] = q; out[5 * i + 3] = mx; out[5 * i + 4] = o3;
    }
    for (long i = 0; i < nq; ++i) printf("%ld %ld %ld %ld %ld\n", out[5 * i], out[5 * i + 1], out[5 * i + 2], out[5 * i + 3], out[5 * i + 4]);
}

// CLOVER sustained energy harness (Energy_3, 2026-12-06; predictions model/predictions_clover_energy.md). Our code; includes CLOVER's linear-scans.cu (third party, not copied) with its main renamed.
// Build: nvcc -O3 -DNDEBUG -arch=sm_89 -std=c++20 -w -I<clover>/include -DCLOVER_SRC=<clover>/src clover_energy.cu -o clover_energy
// Usage: clover_energy ALG FILE N Q K SECONDS CHECK OUTJSON    ALG 0 bitonic, 1 warpwise, 2 hubs; queries = the first Q points (hubs and bitonic: Q must equal N, F237);
//   dispatch_knn is called once (discarded), then repeatedly until SECONDS and at least 3 calls; t0 and t1 of that window are CLOCK_MONOTONIC seconds (the clock of Python's time.monotonic),
//   for the NVML sampler of the parent. CHECK sampled queries (CHECK >= Q: every query) are compared with a CPU double precision brute force, tie tolerance 1e-6 relative.
#include <set>
#include <cmath>
#include <random>
#include <ctime>
#define main clover_unused_main
#define STR2(x) #x
#define STR(x) STR2(x)
#include STR(CLOVER_SRC/linear-scans.cu)
#undef main
int main(int argc, char **argv) {
    if (argc < 9) { std::cerr << "usage: ALG FILE N Q K SECONDS CHECK OUTJSON\n"; return 2; }
    int alg = atoi(argv[1]); std::string src = argv[2]; std::size_t N = atol(argv[3]), Q = atol(argv[4]), K = atol(argv[5]); double secs = atof(argv[6]); std::size_t CH = atol(argv[7]); std::string outj = argv[8];
    if (alg != 1 && Q != N) { std::cerr << "hubs and bitonic answer all N points: Q must equal N\n"; return 2; }
    { FILE *t = fopen(outj.c_str(), "rb"); if (t) { fclose(t); std::cerr << "output exists\n"; return 2; } }
    std::vector<float> d(N * 3);
    { std::ifstream f(src); std::string l; std::size_t i = 0; while (i < N && std::getline(f, l)) { for (auto &c : l) if (c == ',') c = ' '; std::istringstream s(l); s >> d[3*i] >> d[3*i+1] >> d[3*i+2]; ++i; } if (i < N) { std::cerr << "short file\n"; return 2; } }
    std::vector<idx_t> Qv(Q); std::iota(Qv.begin(), Qv.end(), 0);   // the first Q points as queries (the rows' queries)
    auto mono = [] { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; };
    std::pair<thrust::host_vector<idx_t>, thrust::host_vector<float>> res;
    double w0 = mono(); res = dispatch_knn<float, 3>(d, Qv, Algorithm(alg), K, N, Q); double warm_s = mono() - w0;   // discarded call (context, allocations)
    std::vector<double> calls; double t0 = mono(), t1 = t0;
    while (calls.size() < 3 || t1 - t0 < secs) { double a = mono(); res = dispatch_knn<float, 3>(d, Qv, Algorithm(alg), K, N, Q); t1 = mono(); calls.push_back(t1 - a); }
    const auto &knn = res.first;
    std::size_t wrong = 0, far = 0, bad = 0, checked = 0; double recall = 0;
    std::mt19937 g2(1234); std::vector<double> bd(N);
    std::size_t nchk = CH >= Q ? Q : CH;
    for (std::size_t c = 0; c < nchk; ++c) {
        std::size_t qi = CH >= Q ? c : g2() % Q; idx_t q = Qv[qi];
        for (std::size_t j = 0; j < N; ++j) { double a = (double)d[3*q]-d[3*j], b = (double)d[3*q+1]-d[3*j+1], cc = (double)d[3*q+2]-d[3*j+2]; bd[j] = a*a + b*b + cc*cc; }
        std::vector<double> s(bd); std::nth_element(s.begin(), s.begin() + (K-1), s.end()); double kth = s[K-1];
        bool ok = true; std::set<idx_t> seen; std::size_t hit = 0;
        for (std::size_t j = 0; j < K; ++j) { idx_t id = knn[qi*K + j];
            if (id < 0 || (std::size_t)id >= N || !seen.insert(id).second) { ok = false; ++bad; continue; }
            if (bd[id] <= kth * (1 + 1e-6) + 1e-12) ++hit; else { ok = false; ++far; } }
        recall += (double)hit / K; if (!ok) ++wrong; ++checked;
    }
    FILE *fo = fopen(outj.c_str(), "wx"); if (!fo) { std::cerr << "cannot create output\n"; return 2; }
    fprintf(fo, "{\"alg\": %d, \"N\": %zu, \"Q\": %zu, \"K\": %zu, \"t0\": %.9f, \"t1\": %.9f, \"warm_s\": %.6f, \"calls\": [", alg, N, Q, K, t0, t1, warm_s);
    for (std::size_t i = 0; i < calls.size(); ++i) fprintf(fo, "%s%.6f", i ? ", " : "", calls[i]);
    fprintf(fo, "], \"checked\": %zu, \"wrong\": %zu, \"far\": %zu, \"invalid\": %zu, \"recall\": %.6f}\n", checked, wrong, far, bad, checked ? recall / checked : 1.0); fclose(fo);
    std::cout << "calls " << calls.size() << " window " << (t1 - t0) << " s checked " << checked << " wrong " << wrong << std::endl;
    return wrong ? 3 : 0;
}

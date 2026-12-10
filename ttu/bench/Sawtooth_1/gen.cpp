// Sawtooth_1: the F448 soup (same generator as Treelet_3 gen_scene). gen N SEED OUT.tris (36 bytes per triangle). Refuses to overwrite.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
struct V { float x, y, z; };
int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    const unsigned n = (unsigned)atoi(argv[1]); const float e = 3.f / std::cbrt((float)n); std::mt19937 g((unsigned)atoi(argv[2])); std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<V> v; v.reserve(3ull * n);
    for (unsigned i = 0; i < n; ++i) { const float cx = U(g), cy = U(g), cz = U(g);   // Treelet_3 draws the centre with braced init (left to right)
        auto pt = [&]() { const float x = cx + 0.5f * e * U(g); const float y = cy + 0.5f * e * U(g); const float z = cz + 0.5f * e * U(g); return V{x, y, z}; };
        const V a = pt(), b = pt(), c = pt(); v.push_back(a); v.push_back(b); v.push_back(c); }
    FILE *f = fopen(argv[3], "wbx"); if (!f) { fprintf(stderr, "refusing to overwrite %s\n", argv[3]); return 2; }
    fwrite(v.data(), sizeof(V), v.size(), f); fclose(f); return 0;
}

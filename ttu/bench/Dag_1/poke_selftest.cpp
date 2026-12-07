// CPU selftest of ttu/harness/setup3/poke.h (predictions: model/predictions_poke_host.md). No CUDA, no OptiX.
// Usage: poke_selftest DUMP.bin POKES.txt [OUT_EDITED.bin]    exit 0: edit accepted (edited image written to OUT, new file only), 3: refused (reason on stderr)
#include "../../harness/setup3/poke.h"
#include <cstdio>
#include <fstream>
#include <iostream>
static std::string slurp(const char *p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: DUMP POKES [OUT]\n"); return 2; }
    const std::string d = slurp(argv[1]); std::vector<unsigned char> g(d.begin(), d.end()), after; std::string rep, err;
    const bool ok = poke_plan(slurp(argv[2]), g, after, rep, err, getenv("POKE_ALLOW_CYCLE") != nullptr);
    if (!rep.empty()) printf("%s\n", rep.c_str());
    if (!ok) { fprintf(stderr, "REFUSED: %s\n", err.c_str()); return 3; }
    if (argc > 3) { FILE *f = fopen(argv[3], "wbx"); if (!f) { fprintf(stderr, "cannot create %s\n", argv[3]); return 2; } fwrite(after.data(), 1, after.size(), f); fclose(f); }
    printf("ACCEPTED\n"); return 0;
}

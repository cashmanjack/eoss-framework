// LocOpt_1 task 3(a): rewrite a triangle GAS (model/results_bvh_spec.md) in place in depth first order: [x's child group][x's leaf blocks][first child's subtree]...
// The root stays where it was. Changed fields only: +0x10 (leaf blocks, signed bytes from the node), +0x18 (parent) and +0x1c (child group), both in 128 byte units.
// A leaf block shared by two nodes' windows is copied once for each. The buffer must have room (the host allocates three times the build size).
#include <cstdint>
static void loc_repack(CUdeviceptr gas, size_t size, size_t room)
{
    std::vector<uint8_t> G(size); CK(cudaMemcpy(G.data(), (void *)gas, size, cudaMemcpyDeviceToHost));
    auto i32 = [](const uint8_t *p) { int32_t v; memcpy(&v, p, 4); return v; };
    uint64_t root; memcpy(&root, &G[0x20], 8); uint32_t nn; memcpy(&nn, &G[0x58], 4);
    std::vector<uint8_t> O(room, 0); memcpy(O.data(), G.data(), root);
    struct E { uint64_t old, nw, par; };
    std::vector<E> st{{root, root, 0}}; size_t pos = root + 128, nodes = 0, blocks = 0; std::vector<uint8_t> used(size / 128 + 1, 0); size_t distinct = 0;
    while (!st.empty()) {
        const E e = st.back(); st.pop_back(); ++nodes;
        const uint8_t *x = &G[e.old]; uint8_t *y = &O[e.nw]; memcpy(y, x, 128);
        const int32_t w1c = i32(x + 0x1c); int kids = 0; bool leaf = false; uint64_t cur = e.old + (int64_t)i32(x + 0x10), last = cur; unsigned ref = (x[0x17]) & 15;
        const uint64_t first = cur;
        for (int s = 0; s < 12; ++s) {
            const uint8_t *b = x + 0x20 + 8 * s;
            if (b[4] == 0xff && !b[5] && !b[6] && !b[7]) continue;
            if (!b[7]) { ++kids; continue; }
            leaf = true; const unsigned adv = b[7] & 7, end = (b[7] >> 3) & 15; const uint64_t nb = cur + 128ull * adv;
            const uint64_t lb = (end == 15 || end > 0) ? nb : std::max(cur, nb >= 128 ? nb - 128 : nb);
            last = std::max(last, lb);
            if (end == 15) { cur = nb + 128; ref = 0; } else { cur = nb; ref = end; }
        }
        const uint64_t group = pos; pos += 128ull * kids;
        if (kids) { const int32_t d = (int32_t)(((int64_t)group - (int64_t)e.nw) / 128); memcpy(y + 0x1c, &d, 4); }
        { const int32_t d = e.nw == root ? 0 : (int32_t)(((int64_t)e.par - (int64_t)e.nw) / 128); memcpy(y + 0x18, &d, 4); }
        if (leaf) {
            if (first + 128 > size || last + 128 > size || pos + (last - first) + 128 > room) { fprintf(stderr, "repack: leaf window out of range\n"); exit(2); }
            const int64_t d = (int64_t)pos - (int64_t)e.nw; if (d > INT32_MAX) { fprintf(stderr, "repack: offset too large\n"); exit(2); }
            const int32_t d32 = (int32_t)d; memcpy(y + 0x10, &d32, 4);
            for (uint64_t o = first; o <= last; o += 128) { memcpy(&O[pos], &G[o], 128); pos += 128; ++blocks; if (!used[o / 128]) { used[o / 128] = 1; ++distinct; } }
        }
        for (int k = kids - 1; k >= 0; --k) st.push_back({e.old + 128ull * (uint64_t)((int64_t)w1c + k), group + 128ull * k, e.nw});
        if (pos > room) { fprintf(stderr, "repack: no room\n"); exit(2); }
    }
    if (nodes != nn) { fprintf(stderr, "repack: walked %zu nodes of %u\n", nodes, nn); exit(2); }
    CK(cudaMemcpy((void *)gas, O.data(), pos, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
    printf("MOPT repack: %zu nodes, %zu leaf blocks written (%zu distinct), %zu of %zu bytes used\n", nodes, blocks, distinct, pos, size);
}

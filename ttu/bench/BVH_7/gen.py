"""soup generator: gen.py N SEED OUT.tris  (9 floats per triangle; random triangles in the unit cube, edge about 0.3 N^(-1/3) so they overlap a little; float32 values)"""
import random, struct, sys
n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
r = random.Random(seed); s = 0.3 * n ** (-1 / 3) if n > 1 else 0.3
with open(out, 'xb') as f:
    for _ in range(n):
        c = [r.random() for _ in range(3)]
        for _ in range(3): f.write(struct.pack('<3f', *[c[a] + (r.random() - 0.5) * s for a in range(3)]))

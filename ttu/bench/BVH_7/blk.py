import struct
def bits_of(blk): return int.from_bytes(blk, 'little')
def decode_stream(blk, nvert_extra, widths=None):
    C = struct.unpack_from('<I', blk, 124)[0]
    w = widths or [((C >> (5 * a)) & 31) + 1 for a in range(3)]
    tz = (C >> 24) & 31   # shared trailing zero bits of every stored coordinate (found on the edit scene, 2026-12-07)
    big = bits_of(blk); anchor = struct.unpack_from('<3I', blk, 0); pos = 96; out = [anchor]
    for _ in range(nvert_extra):
        v = []
        for a in range(3):
            lo = (big >> pos) & ((1 << w[a]) - 1); pos += w[a]
            m = ((1 << w[a]) - 1) << tz
            v.append((anchor[a] & ~m & 0xffffffff) | (lo << tz))
        out.append(tuple(v))
    return out, w, pos

def decode_ids(blk, nt):
    """prim ids of a block: prim0 = low 30 bits of the third footer word, the others are the low (f+1) bits of the id (f = C bits 15..19), above them prim0's bits;
    id k sits at bit top - w*k with top = 944 - 14*(nt-2) (found on 1000 and 100k soups; rule for nt > 4 with duplicates is open)."""
    big = int.from_bytes(blk, 'little'); C = (big >> 992) & 0xffffffff; w = ((C >> 15) & 31) + 1
    p0 = (big >> 960) & 0x3fffffff
    if (big >> 928) & 0xffffffff == 0x80000000 and (big >> 896) & 0xffffffff == 0: return [p0] * nt, 0   # single triangle footer: every reference is prim 0 (17 reference blocks of one triangle)
    top = 944 - 14 * (nt - 2); m = (1 << w) - 1
    return [p0] + [(p0 & ~m) | ((big >> (top - w * k)) & m) for k in range(1, nt)], w

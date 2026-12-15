"""Store words of the SM75 IAS traversal group (F902), computed from the private SM75 IAS pipeline dump by running the straight line
code in front of the group (dump offsets 0xa400 .. 0xa740, the function's start to just before TTUOPEN.DUAL at 0xa750) as NVIDIA's
own disassembler prints it (nvdisasm -b SM75, one instruction at a time). No NVIDIA bytes are written; the output is 8 words and P0.

    ias_words_sm75.py IAS_DUMP_m10000.bin [OUT.txt] [--flags 0xNN] [--mask 0xNN]

Inputs of the first query, read from the SM75 raygen in the same dump (0x6a00 .. 0x6bb0): R10..R12 origin, R13 tmin, R14..R16 direction,
R17 tmax, R18:R19 = IAS address (handle & ~0x7f), R31 = (flags << 16) | (mask << 8) | 1, R21 = -1. The 64 bit word at IAS + 0x20 comes
from the host. Every other register at entry is UNKNOWN (taint): if a store that runs (by the group's own predicates) reads an
unknown value, or an instruction form is not handled, the script stops. TTUST off, Rb, Rc stores Rc:Rc+1 as the low 64 bits and
Rb:Rb+1 as the high 64 bits (protocol.md, F441). SM75 group stores: 0 = (Rc R52, Rb R50), 0x80 = (R28, R50), @P0 0x200 = (R2, R6)."""
import os, re, subprocess, struct, sys, tempfile

M32 = 0xffffffff
START, GROUP = 0xa400, 0xa750
NVDIS = os.path.expanduser('~/opt/cuda-12.8/bin/nvdisasm')


def listing(dump):
    d = open(dump, 'rb').read(); out = []
    with tempfile.TemporaryDirectory(dir='/dev/shm') as t:
        p = os.path.join(t, 'i.bin')
        for o in range(START, GROUP, 16):
            open(p, 'wb').write(d[o:o + 16])
            r = subprocess.run([NVDIS, '-b', 'SM75', p], capture_output=True, text=True)
            m = [l for l in r.stdout.splitlines() if '/*0000*/' in l]
            if not m: sys.exit('STOP: nvdisasm cannot decode dump offset %#x' % o)
            out.append((o, re.sub(r'\s+', ' ', m[0].split('*/', 1)[1].split(';')[0]).strip().replace('.reuse', '')))
    return out


def f2u(x): return struct.unpack('<I', struct.pack('<f', x))[0]


def run(dump, flags=0, mask=0xff, ias=0x7f0000001c00, word20=0x80, ray=(0.25, -0.25, -1.0, 0.0, 0.0, 0.0, 1.0, 1e16)):
    R = [None] * 256; P = [None] * 7 + [True]
    for k, v in zip(range(10, 18), ray): R[k] = f2u(v)
    R[18], R[19] = ias & M32, ias >> 32
    R[31] = (flags << 16) | (mask << 8) | 1
    R[21] = M32
    def rv(t):
        t = t.strip()
        if t == 'RZ': return 0
        if t.startswith('R'): return R[int(t[1:])]
        if t.startswith('-0x'): return (-int(t[1:], 16)) & M32
        if t.startswith('0x') or t.isdigit(): return int(t, 0) & M32
        sys.exit('STOP: operand %s' % t)
    def pv(t):
        t = t.strip(); neg = t.startswith('!'); t = t.lstrip('!')
        v = True if t == 'PT' else P[int(t[1:])]
        return None if v is None else (v ^ neg)
    def setr(t, v): R[int(t[1:])] = v
    def U(*a): return any(x is None for x in a)
    trace = []
    for o, ins in listing(dump):
        op, _, rest = ins.partition(' '); a = [x.strip() for x in rest.split(',')] if rest else []
        if op in ('BMOV.32.CLEAR', 'BSSY'): pass
        elif op == 'MOV' or op == 'IMAD.MOV.U32':
            src = a[1] if op == 'MOV' else a[3]
            if op == 'IMAD.MOV.U32': assert a[1] == 'RZ' and a[2] == 'RZ', ins
            setr(a[0], rv(src))
        elif op == 'LDG.E.64.CONSTANT.SYS':
            assert a[0] == 'R2' and a[1] == '[R18+0x20]', ins
            R[2], R[3] = word20 & M32, word20 >> 32
        elif op == 'SHF.R.U32.HI':
            assert a[1] == 'RZ', ins; c, n = rv(a[3]), rv(a[2]); setr(a[0], None if U(c) else c >> n)
        elif op == 'LOP3.LUT':
            if a[0].startswith('P'):
                pd, x, y, z, lut = a[0], rv(a[2]), rv(a[3]), rv(a[4]), int(a[5], 16); assert a[1] == 'RZ' and a[6] == '!PT', ins
            else:
                pd, x, y, z, lut = None, rv(a[1]), rv(a[2]), rv(a[3]), int(a[4], 16); assert a[5] == '!PT', ins
            if U(x, y, z): v = None
            else:
                v = 0
                for k in range(32): v |= ((lut >> ((((x >> k) & 1) << 2) | (((y >> k) & 1) << 1) | ((z >> k) & 1))) & 1) << k
            if pd: P[int(pd[1:])] = None if v is None else v != 0
            else: setr(a[0], v)
        elif op == 'SEL':
            c = pv(a[3]); x, y = rv(a[1]), rv(a[2]); setr(a[0], None if c is None else (x if c else y))
        elif op in ('FSETP.NEU.FTZ.AND', 'FSETP.EQ.FTZ.AND'):
            assert a[1] == 'PT' and a[3] == 'RZ', ins
            x, c = rv(a[2]), pv(a[4])
            if U(x, c): P[int(a[0][1:])] = None
            else:
                z = (x & 0x7fffffff) == 0 or (x & 0x7f800000) == 0   # FTZ: denormals count as zero (no NaN inputs here)
                P[int(a[0][1:])] = ((not z) if 'NEU' in op else z) and c
        elif op == 'IADD3':
            if len(a) == 5:   # IADD3 Rd, Pcarry, Ra, Rb, Rc
                x, y, z = rv(a[2]), rv(a[3]), rv(a[4]); s = None if U(x, y, z) else x + y + z
                setr(a[0], None if s is None else s & M32); P[int(a[1][1:])] = None if s is None else s > M32
            else:
                x, y, z = rv(a[1]), rv(a[2]), rv(a[3]); setr(a[0], None if U(x, y, z) else (x + y + z) & M32)
        elif op == 'IMAD.X':
            assert a[2] == '0x1', ins; x, z, c = rv(a[1]), rv(a[3]), pv(a[4]); setr(a[0], None if U(x, z, c) else (x + z + int(c)) & M32)
        elif op == 'ISETP.NE.AND':
            assert a[1] == 'PT' and a[4] == 'PT', ins; x, y = rv(a[2]), rv(a[3]); P[int(a[0][1:])] = None if U(x, y) else x != y
        elif op == 'CS2R':
            assert a[1] == 'SRZ', ins; n = int(a[0][1:]); R[n] = R[n + 1] = 0
        elif op == 'PRMT':
            x, s, c = rv(a[1]), rv(a[2]), rv(a[3])
            if U(x, c): setr(a[0], None)
            else:
                src = x | (c << 32); v = 0
                for k in range(4):
                    nib = (s >> (4 * k)) & 0xf; assert nib < 8, ins
                    v |= ((src >> (8 * nib)) & 0xff) << (8 * k)
                setr(a[0], v)
        else:
            sys.exit('STOP: unhandled instruction at %#x: %s' % (o, ins))
        trace.append((o, ins))
    return R, P, trace


if __name__ == '__main__':
    args = sys.argv[1:]; opt = {}
    for k in ('--flags', '--mask'):
        if k in args: i = args.index(k); opt[k] = int(args[i + 1], 0); del args[i:i + 2]
    R, P, tr = run(args[0], opt.get('--flags', 0), opt.get('--mask', 0xff))
    print('emulated %d instructions (0x%x .. 0x%x), all forms handled' % (len(tr), START, GROUP))
    if P[0] is None: sys.exit('STOP: P0 unknown')
    print('P0 = %s: %s' % (P[0], '@P0 0x200 runs, @!P0 0x100 0x180 0x190 off' if P[0] else 'the predicated off stores would run: not supported'))
    if not P[0]: sys.exit(1)
    need = {'store 0 (low R52:R53, high R50:R51)': [52, 53, 50, 51], 'store 0x80 (low R28:R29, high R50:R51)': [28, 29, 50, 51],
            'store 0x200 high (R6:R7)': [6, 7]}
    words = []
    for n, regs in need.items():
        vals = [R[r] for r in regs]
        if None in vals: sys.exit('STOP: %s reads an unknown register: %s' % (n, [r for r in regs if R[r] is None]))
        print('%-40s %s' % (n, ' '.join('%08x' % v for v in vals))); words += vals
    ias, w20 = 0x7f0000001c00, 0x80
    lo = (ias + w20) & ((1 << 64) - 1)
    print('store 0x200 low (R2:R3) = IAS + word at IAS+0x20, high word | 0x10000000: test IAS %#x word 0x80 -> %08x %08x (emulated %08x %08x)' % (
        ias, lo & M32, (lo >> 32) | 0x10000000, R[2], R[3]))
    assert R[2] == lo & M32 and R[3] == ((lo >> 32) | 0x10000000), 'pointer rule differs'
    if len(args) > 1:
        with open(args[1], 'x') as f: f.write(' '.join('%08x' % x for x in words[:8]) + '\n')

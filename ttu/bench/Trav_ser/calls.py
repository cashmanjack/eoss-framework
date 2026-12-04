"""CPU only. For each pipeline's 256 KB code window (Trav_ser read, --down 3): every direct absolute call and its target function (to the first return or exit followed by padding),
followed recursively; TTU instructions in each; which target functions only one pipeline has (by hash of the instruction mnemonics).   calls.py RAWDIR"""
import glob, hashlib, os, re, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from eoss.isa.model import ISASpec
from eoss.tui.decode import Decoder

dec = Decoder(ISASpec.load(sm=89))
NV = os.path.expanduser('~/opt/cuda-12.8/bin/nvdisasm')


def one(b, cache={}):
    if b not in cache:
        open('/dev/shm/serx_one.bin', 'wb').write(b)
        r = subprocess.run([NV, '-ndf', '--binary', 'SM89', '/dev/shm/serx_one.bin'], capture_output=True, text=True)
        m = re.search(r'/\*0000\*/\s+(.*?);', r.stdout)
        cache[b] = m[1].strip() if m else '??'
    return cache[b]


funcsets = {}
for v in ('trace', 'traverse', 'reorder'):
    stem = sorted(glob.glob('%s/%s_2*.bin' % (sys.argv[1], v)))[-1]
    X = int(re.search(r'fnaddr code at (0x[0-9a-f]+)', open(stem[:-4] + '.log').read())[1], 16)
    img = b''.join(open(p, 'rb').read() for p in (stem + '.3', stem + '.2', stem + '.1', stem))
    base = X - 0x30000
    n = len(img) // 16
    M = [dec.decode(16 * i, img[16 * i:16 * i + 16]).mnemonic for i in range(n)]
    ttu = [i for i in range(n) if 'TTU' in M[i]]
    calls = {}
    for i in range(n):
        if 'CALL' in M[i]:
            calls[i] = one(img[16 * i:16 * i + 16])
    absn = {i: int(m[1], 16) for i, t in calls.items() if (m := re.search(r'CALL\.ABS\.\S* (0x[0-9a-f]+)', t))}
    ind = sum(1 for t in calls.values() if re.search(r'CALL\.ABS\.\S* R', t))
    inside = {i: a for i, a in absn.items() if base <= a < base + len(img)}

    def func(a):
        """instructions from address a up to the first unpredicated RET / EXIT / BRX that is followed by a self branch or NOP."""
        s = (a - base) // 16
        k = s
        while k < n - 1 and not (M[k].split()[0].startswith(('RET', 'EXIT', 'BRX')) and M[k + 1].split()[-1].startswith(('BRA', 'NOP'))):
            k += 1
        return s, k + 1

    seen, todo = {}, sorted(set(inside.values()))
    while todo:
        a = todo.pop()
        s, e = func(a)
        sub = []
        for i in range(s, e):
            if i in absn and base <= absn[i] < base + len(img):
                sub.append(absn[i])
            elif i in calls and (m := re.search(r'CALL\.REL\.\S* (0x[0-9a-f]+)', calls[i])):
                t = base + 16 * i + int(m[1], 16)   # relative target printed from the chunk start (one instruction file)
                if base <= t < base + len(img):
                    sub.append(t)
        seen[a] = dict(len=e - s, ttu=sum(1 for i in range(s, e) if i in set(ttu)), ind=sum(1 for i in range(s, e) if i in calls and re.search(r'CALL\.ABS\.\S* R', calls[i])),
                       h=hashlib.sha256(' '.join(M[s:e]).encode()).hexdigest()[:10], sub=sub, warpsync=sum('WARPSYNC' in M[i] for i in range(s, e)))
        todo += [t for t in sub if t not in seen and t not in todo]
    funcsets[v] = {d['h'] for d in seen.values()}
    print('== %s: %d TTU instructions in the window; %d calls: %d direct absolute (%d to targets inside the window), %d through a register' % (v, len(ttu), len(calls), len(absn), len(inside), ind))
    print('   TTU runs at', sorted({hex(16 * i // 0x400 * 0x400) for i in ttu}))
    outside = sorted({a - X for i, a in absn.items() if i not in inside})
    print('   direct targets outside the window (relative to the first window):', outside)
    for a in sorted(seen):
        d = seen[a]
        print('   callee at %+8d: %4d instructions, TTU %d, register calls %d, WARPSYNC %d, calls %s, hash %s' % (a - X, d['len'], d['ttu'], d['ind'], d['warpsync'], [t - X for t in d['sub']], d['h']))
for v, s in funcsets.items():
    print(v, 'callee hashes not in the other two:', len(s - set().union(*[o for w, o in funcsets.items() if w != v])))

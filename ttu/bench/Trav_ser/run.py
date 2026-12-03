"""Trav_ser: does optixTraverse / reorder code hold traversal unit instructions? (predictions: model/predictions_ser.md)

    run.py build                CPU only: one directory per variant under /dev/shm/ser (memdump + its own raygen PTX)
    run.py read RAWDIR          per variant ONE process: OptiX launch, then 64 KB windows at fnaddr-0x10000, -0x20000, -0x30000 (kernel loads). No TTU code of ours.
    run.py analyze RAWDIR       CPU only: decode the windows with the EoSS SM89 Decoder, list every TTU instruction, compare the groups
Raw windows are NVIDIA code: keep them in notes/ only. File names are timestamped and never overwritten."""
import glob, hashlib, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
DUMP = os.path.join(ROOT, 'ttu', 'optix_dump'); TOP = '/dev/shm/ser'
VARIANTS = ['trace', 'traverse', 'reorder']
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))


def sh(c, **kw):
    p = subprocess.run(c, capture_output=True, text=True, **kw)
    if p.returncode:
        sys.exit('FAILED %s\n%s\n%s' % (' '.join(c), p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout


def build():
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    for k, v in enumerate(VARIANTS):
        d = os.path.join(TOP, v); os.makedirs(d, exist_ok=True)
        sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + DUMP, '-DVARIANT=%d' % k, '-o', d + '/memdump_dev.ptx', os.path.join(HERE, 'ser_dev.cu')])
        sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', d + '/memdump', os.path.join(DUMP, 'memdump.cu'), '-lcuda'])
        print('built', v)


def read(raw):
    import gpucfg
    cfg = gpucfg.load()
    os.makedirs(raw, exist_ok=True)
    for v in VARIANTS:
        r = sh(['nvidia-smi', '-i', str(cfg.index), '--query-compute-apps=pid', '--format=csv,noheader'])
        if r.strip():
            sys.exit('GPU in use; not running')
        stem = os.path.join(raw, '%s_%s' % (v, time.strftime('%Y%m%dT%H%M%S')))
        p = subprocess.run(['timeout', '-k', '2', '30', os.path.join(TOP, v, 'memdump'), 'read', '--fnrel', '-0x10000', '--method', 'kernel', '--len', '65536',
                            '--down', '2', '--out', stem + '.bin'], env=cfg.env(), capture_output=True, text=True)
        open(stem + '.log', 'x').write(p.stdout + p.stderr + 'exit %d\n' % p.returncode)
        print(v, 'GPU', cfg.index, 'exit', p.returncode)
        print('\n'.join(l for l in (p.stdout + p.stderr).splitlines() if not l.startswith('  +')))


def analyze(raw):
    sys.path.insert(0, ROOT)
    from eoss.isa.model import ISASpec
    from eoss.tui.decode import Decoder
    dec = Decoder(ISASpec.load(sm=89))
    ref = open(os.path.join(ROOT, 'notes', 'setup4', 'sm89_pipeline_fnaddr-0x14000.bin'), 'rb').read()

    def ttu(data):
        out = []
        for i in range(0, len(data) - 15, 16):
            b = data[i:i + 16]
            d = dec.decode(i, b)
            if d.mnemonic.upper().startswith('TTU') and not d.n_failed:
                out.append((i, d.mnemonic, b))
        return out

    def groups(L):
        G = []
        for i, m, b in L:
            if m.upper().startswith('TTUOPEN'):
                G.append([])
            if G:
                G[-1].append((i, m, b))
        return G

    def show(name, data, base):
        L = ttu(data)
        print('  %-10s %d TTU instructions' % (name, len(L)))
        for g in groups(L):
            blob = b''.join(b for _, _, b in g)
            print('     group at %#x: %d instructions, span %d bytes, sha %s' % (base + g[0][0], len(g), g[-1][0] + 16 - g[0][0], hashlib.sha256(blob).hexdigest()[:12]))
        if L and not groups(L):
            print('     ', sorted({m for _, m, _ in L}))
        return L

    print('reference (Setup_4 optixTrace dump):')
    show('setup4', ref, -0x14000)
    for v in VARIANTS:
        stems = sorted(glob.glob('%s/%s_2*.bin' % (raw, v)))
        if not stems:
            continue
        stem = stems[-1]
        print(v, os.path.basename(stem))
        for w, f in enumerate([stem, stem + '.1', stem + '.2']):
            if not os.path.exists(f):
                print('  window %d missing' % w); continue
            show('window %d' % w, open(f, 'rb').read(), -0x10000 * (w + 1))


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build()
    else:
        {'read': read, 'analyze': analyze}[sys.argv[1]](sys.argv[2])

"""Ray mask 0 (predictions: model/predictions_mask0.md). Own checked builds; only data words and the host's instance mask change. GPU 1.

    run.py build                  single GAS (--emit candidate build) and instance level (--ias) builds, words per mask pair, under /dev/shm/mask0 (no GPU run)
    run.py gas RAW STAGE LANES A B GEOM SCENE...     GEOM = opaque | nonop; A, B = mask bytes in hex
    run.py ias RAW STAGE RAYMASK INSTMASK GEOM
    run.py report RAW"""
import glob, json, os, shutil, struct, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SEM = os.path.join(HERE, '..', 'Trav_sem'); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, SEM)
import run as T2  # noqa: E402
import importlib.util
spec = importlib.util.spec_from_file_location('tc', os.path.join(HERE, '..', 'Trav_commit', 'run.py')); TC = importlib.util.module_from_spec(spec); spec.loader.exec_module(TC)

TOP = '/dev/shm/mask0'
DUMP = os.path.join(ROOT, 'notes', 'q3', 'ias', 'ias_a.bin')
PAIRS = [(a, b) for a in (0, 1, 0xff) for b in (0, 1, 0xff)] + [(m, m) for m in (2, 0x0f, 0x80)]
RAYM = [0xff, 0x0f, 0xf0, 0x00]
SPLIT = [(0xf0, 0x0f), (0x0f, 0xf0), (0x00, 0xff), (0xff, 0x00)]


def gas_words(a, b):
    w = [int(x, 16) for x in T2.words_of('none')]
    for k in (0, 4):
        w[k] = (w[k] & 0x00ffffff) | (a << 24)
        w[k + 2] = (w[k + 2] & 0xff00ffff) | (b << 16)
    return ' '.join('%08x' % x for x in w) + '\n'


def build():
    TC.TOP = TOP + '/gas'
    TC.build()
    for a, b in PAIRS:
        d = '%s/gas/m%02x%02x' % (TOP, a, b); os.makedirs(d, exist_ok=True)
        for f in glob.glob(TOP + '/gas/setup3*'):
            if os.path.isfile(f):
                shutil.copy(f, d)
        open(d + '/words.txt', 'w').write(gas_words(a, b))
    d = TOP + '/ias'; os.makedirs(d, exist_ok=True)
    for f in ('setup3', 'setup3_dev.ptx'):
        shutil.copy(TOP + '/gas/' + f, d)
    for stage in (0, 1):
        b = '%s/ias_s%d' % (d, stage)
        T2.sh([T2.VENV, os.path.join(T2.S3, 'build_patch.py'), '--stage', str(stage), '--bin', d + '/setup3', '--dump', DUMP, '--ias', '--out', b])
        out = T2.sh([T2.VENV, os.path.join(T2.S3, 'check_seq.py'), b])
        assert 'ALL PASS' in out.strip().splitlines()[-1], out
        print('ias stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    for m in RAYM:
        e = '%s/r%02x' % (d, m); os.makedirs(e, exist_ok=True)
        for f in glob.glob(d + '/*'):
            if os.path.isfile(f):
                shutil.copy(f, e)
        T2.sh(['/usr/bin/python3', os.path.join(T2.S3, 'ias_words.py'), DUMP, e + '/words.txt', '--mask', hex(m)])
        print('ias words ray mask %02x: %s' % (m, open(e + '/words.txt').read().strip()))
    base = open(d + '/rff/words.txt').read().split()
    for a, b in SPLIT:
        e = '%s/r%02x%02x' % (d, a, b); os.makedirs(e, exist_ok=True)
        for f in glob.glob(d + '/*'):
            if os.path.isfile(f):
                shutil.copy(f, e)
        w = [int(x, 16) for x in base]
        for k in (0, 4):
            w[k] = (w[k] & 0x00ffffff) | (a << 24); w[k + 2] = (w[k + 2] & 0xff00ffff) | (b << 16)
        open(e + '/words.txt', 'w').write(' '.join('%08x' % x for x in w) + '\n')
        print('ias words A=%02x B=%02x: %s' % (a, b, open(e + '/words.txt').read().strip()))


def gas(raw, st_, lanes, a, b, geom, scenes):
    for s in scenes:
        o = T2.stamp(raw, 'gas_s%s_m%02x%02x_%s_%d_%s' % (st_, a, b, geom, lanes, s.replace(':', '_')))
        extra = ['--resume', '40', '--cands', '1', '--commit', 'none'] + (['--gopaque'] if geom == 'opaque' else [])
        if lanes == 1:
            extra += ['--active', '1', '--idle', 'mask']
        TC.TOP = TOP + '/gas'
        j = TC.go('%s/gas/m%02x%02x/setup3_s%s' % (TOP, a, b, st_), s, o, extra)
        if st_ == '0':
            continue
        A = TC.answers(j)[:lanes]
        if j['cands_status'] != 'no error' or j['cands'][0]['finished'] != 32:
            sys.exit('STOP: ' + o)
        h = [[x for x in L if x['hit']] for L in A]
        print('GAS A=%02x B=%02x %-6s %-11s %2d lane(s): answers with a hit %s, candidate bit %s, lane0 prims %s' %
              (a, b, geom, s, lanes, sorted(set(map(len, h))), sorted({x['cand'] for L in h for x in L}), [x['prim'] for x in h[0]][:17]), flush=True)


def ias(raw, st_, m, im, geom):
    tag = m if isinstance(m, str) else '%02x' % m
    o = T2.stamp(raw, 'ias_s%s_r%s_i%02x_%s' % (st_, tag, im, geom))
    p = subprocess.run([T2.VENV, os.path.join(T2.S3, 'run.py'), '%s/ias/r%s/ias_s%s' % (TOP, tag, st_), 'hit', 'zero', o, '--ias', '--imask', str(im), '--scene', 'tri1', '--warps', '1']
                       + (['--gopaque'] if geom == 'opaque' else []), capture_output=True, text=True, env=T2.ENV)
    log = p.stdout + p.stderr
    open(o[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log or 'ttu_one: no error' not in log:
        sys.exit('STOP: %s\n%s' % (o, log[-2500:]))
    j = json.load(open(o))
    if st_ == '0':
        print('IAS stage 0 ok ray %s inst %02x %s' % (tag, im, geom)); return
    r = j['out']
    L = r[0]
    regs = (3, 6, 7, 24, 25, 26, 27)   # IAS group results: R3 hit, R6:R7 distance (R7 the t word), R24:R25 u v, R26:R27 pair (miss: R6, R7, R24, R25 all ones)
    same = all([x[k] for k in regs] == [L[k] for k in regs] for x in r[:32])
    print('IAS ray %s inst %02x %-6s: R3 %x, R6 %08x R7 %08x, pair %s, u v %08x %08x, all lanes equal %s' %
          (m if isinstance(m, str) else '%02x' % m, im, geom, L[3], L[6], L[7], 'zero' if not (L[26] or L[27]) else 'non zero', L[24], L[25], same), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'gas':
            gas(raw, sys.argv[3], int(sys.argv[4]), int(sys.argv[5], 16), int(sys.argv[6], 16), sys.argv[7], sys.argv[8:])
        elif cmd == 'ias':
            ias(raw, sys.argv[3], sys.argv[4] if len(sys.argv[4]) == 4 else int(sys.argv[4], 16), int(sys.argv[5], 16), sys.argv[6])   # RAYMASK of 4 hex digits = bytes A and B separately

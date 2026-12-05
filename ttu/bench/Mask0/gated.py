"""Mask 0 repeat with miss rays, under the stage gate (predictions model/next6/predictions.md). The builds, words and run paths are those of run.py; only the rays differ
between hit and miss cases. Every stage 1 case has its own stage 0 case; ttu/config/stagegate.py writes the marker only after all of them passed.   gated.py RAW"""
import json, os, struct, sys
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('mask0_run', os.path.join(HERE, 'run.py')); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)   # not 'import run': run.py itself imports another run
T2, TC = M.T2, M.TC
sys.path.insert(0, os.path.join(M.ROOT, 'ttu', 'config'))
import stagegate  # noqa: E402
WRAP = os.path.join(T2.S3, 'run.py')
TOP = M.TOP
SCENES = ['clus:16', 'layers:1:8']
PAIRS = [(0xff, 0xff), (0, 0xff), (0xff, 0), (0, 0)]                       # single structure: bytes A, B
IASM = [(0xff, 0xff), (0x00, 0xff), (0xff, 0x00), (0x00, 0x00)]            # instance level: ray mask, instance mask


def rayfile(s, kind):
    return '%s/gas/%s_%s.bin' % (TOP, kind, s.replace(':', '_'))


def gas_args(s, geom, kind, lanes, out):
    a = ['file:' + rayfile(s, kind), 'zero', out, '--scene', s, '--warps', '1', '--resume', '40', '--cands', '1', '--commit', 'none'] + (['--gopaque'] if geom == 'opaque' else [])
    return a + (['--active', '1', '--idle', 'mask'] if lanes == 1 else [])


def ias_args(kind, im, geom, out):
    return [kind, 'zero', out, '--ias', '--imask', str(im), '--scene', 'tri1', '--warps', '1'] + (['--gopaque'] if geom == 'opaque' else [])


def launch(binp, args):
    import subprocess
    p = subprocess.run([T2.VENV, WRAP, binp] + args, capture_output=True, text=True, env=T2.ENV)
    log = p.stdout + p.stderr
    out = args[2]
    open(out[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log or 'no error' not in log:
        sys.exit('STOP: %s\n%s' % (out, log[-3000:]))
    return json.load(open(out))


def main(raw):
    os.makedirs(raw, exist_ok=True)
    M.build()
    for s in SCENES:
        R = TC.rays(s)
        for kind, dx in (('hit', 0.0), ('miss', 100.0)):
            open(rayfile(s, kind), 'wb').write(b''.join(struct.pack('<8f', o[0] + dx, o[1], o[2], tmin, *d, tmax) for o, tmin, d, tmax in R))
    G = [(a, b, g, s, k, n) for n in (1, 32) for a, b in PAIRS for g in ('opaque', 'nonop') for s in SCENES for k in ('hit', 'miss')]
    I = [(m, im, g, k) for m, im in IASM for g in ('opaque', 'nonop') for k in ('hit', 'miss')]
    gb = lambda a, b, st: '%s/gas/m%02x%02x/setup3_s%d' % (TOP, a, b, st)
    ib = lambda m, st: '%s/ias/r%02x/ias_s%d' % (TOP, m, st)
    env = T2.ENV
    # the stage 1 file is the same in every words directory; one marker per file, all cases of that file in its stage 0 suite
    n = stagegate.suite(gb(0xff, 0xff, 1), [(gb(a, b, 0), gas_args(s, g, k, ln, T2.stamp(raw, 's0_gas_%02x%02x_%s_%s_%s_%d' % (a, b, g, s.replace(':', '_'), k, ln)))) for a, b, g, s, k, ln in G], WRAP, env)
    print('single structure stage 0 passed, %d cases' % n, flush=True)
    n = stagegate.suite(ib(0xff, 1), [(ib(m, 0), ias_args(k, im, g, T2.stamp(raw, 's0_ias_r%02x_i%02x_%s_%s' % (m, im, g, k)))) for m, im, g, k in I], WRAP, env)
    print('instance level stage 0 passed, %d cases' % n, flush=True)
    for a, b, g, s, k, ln in G:
        j = launch(gb(a, b, 1), gas_args(s, g, k, ln, T2.stamp(raw, 's1_gas_%02x%02x_%s_%s_%s_%d' % (a, b, g, s.replace(':', '_'), k, ln))))
        A = TC.answers(j)[:ln]
        if j['cands_status'] != 'no error' or j['cands'][0]['finished'] != 32:
            sys.exit('STOP: unfinished')
        h = [[x for x in L if x['hit']] for L in A]
        print('GAS A=%02x B=%02x %-6s %-11s %-4s %2d lane(s): hits per lane %s, candidate bit %s, lane0 (prim,t) %s' %
              (a, b, g, s, k, ln, sorted(set(map(len, h))), sorted({x['cand'] for L in h for x in L}), [(x['prim'], round(x['t'], 3)) for x in h[0]]), flush=True)
    for m, im, g, k in I:
        j = launch(ib(m, 1), ias_args(k, im, g, T2.stamp(raw, 's1_ias_r%02x_i%02x_%s_%s' % (m, im, g, k))))
        r = j['out']; L = r[0]; regs = (3, 6, 7, 24, 25, 26, 27)
        print('IAS ray %02x inst %02x %-6s %-4s: R3 %x R6 %08x R7 %08x u v %08x %08x pair %s, all lanes equal %s' %
              (m, im, g, k, L[3], L[6], L[7], L[24], L[25], 'non zero' if L[26] or L[27] else 'zero', all([x[i] for i in regs] == [L[i] for i in regs] for x in r[:32])), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

"""SM75 build variants against the plain IAS base (2026-12-14, Cashman-laptop; the variant rule of 2026-11-24: hit ray AND miss ray, result registers).

    variant_run.py OUTDIR BUILDROOT NAME[:hostargs] ...        BUILDROOT/NAME/ias75_s0|s1; NAME 'plain' is run first as the base. (env: TTU_GPU, LAPTOP_TTU_APPROVED)

Per variant: stage 0 (both rays) through the stage gate, then stage 1, one block, one warp, 5 launches: tri1 hit, then par:1024:s miss. Checks: every lane equals OptiX
(hit / t / u / v / face / prim, or no hit), every launch equals the first, and registers 2, 3, 6, 7, 24, 25, 40..53 equal the plain base's (address registers 6, 7 and 42:43 are
compared relative to the GAS of their own process). Raw files timestamped, never overwritten. The first failure of any kind stops the runner.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
RUN = os.path.join(ROOT, 'ttu', 'harness', 'setup3', 'run.py')
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, HERE)
import stagegate  # noqa: E402
import phaseD_run  # noqa: E402  (check_results: every lane against OptiX)

RAYS = [('tri1', 'hit', ['--scene', 'tri1']), ('par1024', 'miss', ['--scene', 'par:1024:s'])]
REGS = [2, 3, 6, 7, 24, 25] + list(range(40, 54))


def sig(j):
    gas = int(j['gas'], 16) if isinstance(j['gas'], str) else j['gas']
    out = []
    for o in j['out']:
        v = [o[r] for r in REGS]
        if o[3]:   # R6:R7 = leaf block address: compare as an offset from this process's GAS
            v[2], v[3] = ((o[6] | (o[7] << 32)) - gas) & 0xffffffffffff, 0
        k = REGS.index(42)
        if o[43]:   # R42:R43 = a 64 byte granular address (R43 bits 8:0 = address bits 46:38) plus flags: compare the address as an offset from this GAS, the other bits as they are
            v[k], v[k + 1] = (((o[42] | ((o[43] & 0x1ff) << 32)) << 6) - gas) & 0xffffffffffff, o[43] & ~0x1ff
        out.append(v)
    return out


def main():
    outdir, broot, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(outdir, exist_ok=True)
    base = {}; summary = []
    for spec in ['plain'] + [s for s in specs if s != 'plain']:
        name, _, hargs = spec.partition(':'); hargs = hargs.split()
        ts = time.strftime('%Y%m%dT%H%M%S'); pre = os.path.join(os.path.abspath(outdir), '%s%s_%s' % (name, ''.join(hargs).replace('-', '').replace(',', ''), ts))
        s0, s1 = os.path.join(broot, name, 'ias75_s0'), os.path.join(broot, name, 'ias75_s1')
        args = lambda extra: ['--ias', '--sm75', '--repeat', '5'] + extra + hargs
        stagegate.suite(s1, [(s0, [k, 'zero', '%s_%s_s0.json' % (pre, rn)] + args(ex)) for rn, k, ex in RAYS], RUN)
        for rn, k, ex in RAYS:
            out = '%s_%s_s1.json' % (pre, rn)
            p = subprocess.run([sys.executable, RUN, s1, k, 'zero', out] + args(ex), capture_output=True, text=True, timeout=120)
            with open('%s_%s_stdout.txt' % (pre, rn), 'x') as f: f.write(p.stdout + '\n--- stderr\n' + p.stderr)
            if p.returncode or 'ttu_one: no error' not in p.stdout: sys.exit('STOP %s %s: run failed (exit %d), see %s_%s_stdout.txt' % (name, rn, p.returncode, pre, rn))
            j = json.load(open(out))
            n, bad = phaseD_run.check_results(j, k)
            same = all(l.get('same_as_first') for l in j['launches'])
            s = sig(j)
            if name == 'plain': base[rn] = s
            diff = [i for i in range(len(s)) if s[i] != base[rn][i]]
            r = {'variant': name, 'host_args': hargs, 'ray': rn, 'lanes': n, 'wrong_vs_optix': len(bad), 'same_every_launch': same, 'lanes_differ_from_base': len(diff), 'ran': j['launches'][0]['ran']}
            ok = n == 32 and not bad and same and not diff and j.get('ttu_status') == 'no error' and r['ran'] == 1
            r['ok'] = ok; summary.append(r)
            print('%-6s %-14s %-8s %s | vs OptiX wrong %d | vs base differ %d | same every launch %s | blocks ran %d' % (name, ' '.join(hargs), rn, 'OK' if ok else 'FAILED', len(bad), len(diff), same, r['ran']), flush=True)
            if not ok: sys.exit('STOP at %s %s (see %s)' % (name, rn, out))
    with open(os.path.join(outdir, 'summary_%s.json' % time.strftime('%Y%m%dT%H%M%S')), 'x') as f: json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()

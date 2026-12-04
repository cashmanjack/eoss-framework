"""Stale after refit (predictions: model/predictions_refit.md; model/proposal_ttucctl.md Test B). One TTU warp on SM 0, the checked two session group of the sibling builds,
same ray; between the sessions a plain block writes the words OptiX's own update build changed into our own GAS. GPU 1.

    refit_run.py offline RAW            --no-ttu: which words a refit changes, OptiX answer before and after
    refit_run.py s0 RAW | chk RAW       stage 0 of every build; variant check (hit and miss rays) against the plain two session build
    refit_run.py arms RAW [N]           every arm, N launches each"""
import json, os, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); S3 = os.path.join(HERE, '..', '..', 'harness', 'setup3')
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); D = '/dev/shm/refit'
ENV = dict(os.environ, TTU_GPU='1'); ENV.pop('CUDA_VISIBLE_DEVICES', None); ENV.pop('SIB_SM2', None)
SCENES = {'tri1': ('tri1', 'hit'), 'grid144': ('grid:144', 'tri:5')}
CHANGES = [('tri1', 'z:0.5'), ('tri1', 'x:10'), ('grid144', 'z:0.5')]
WHERE = {'sib': 1, 'tpc': 2, 'own': 0}


def run(raw, tag, build, scene, extra, ray=None):
    out = os.path.join(raw, '%s_%s.json' % (tag, time.strftime('%Y%m%dT%H%M%S') + '_%03d' % (time.time_ns() // 1000000 % 1000)))
    s, r = SCENES[scene]
    p = subprocess.run([VENV, os.path.join(S3, 'run.py'), '%s/%s' % (D, build), ray or r, 'zero', out, '--scene', s, '--warps', '1', '--blocks', '1', '--sms', '0,0'] + extra, capture_output=True, text=True, env=ENV)
    log = p.stdout + p.stderr
    open(out[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log:
        sys.exit('STOP: run failed (%s)\n%s' % (out, log[-3000:]))
    j = json.load(open(out)); j['_log'] = log; j['_file'] = out
    for l in j.get('launches', []):
        if l['ran'] != 1 or l.get('sib', {}).get('timedout'):
            sys.exit('STOP: %d blocks ran or sibling timed out (%s)' % (l['ran'], out))
    return j


def f(h):
    return struct.unpack('<f', struct.pack('<I', h))[0]


def answers(j):
    """per launch: (hit bit, t) of lane 0 after the LAST session."""
    out = []
    for l in j['launches']:
        r = l['per_block'][0]['res'][0]
        out.append((r[0] & 1, round(abs(f(r[4])), 4) if r[0] & 1 else None))   # R45 carries the sign bit of a candidate
    return out


def ref(j):
    r = j['ref'][0]
    return (r['hit'], round(f(int(r['t'], 16)), 4) if r['hit'] else None)


def sib(where):
    return ['--sibling', '%d:4:0:0:10' % WHERE[where]]


def offline(raw):
    for sc, ch in CHANGES:
        a = run(raw, 'off_before_%s_%s' % (sc, ch.replace(':', '')), 'twice_s0', sc, ['--no-ttu', '--refit', ch, '--refit-mode', 'write-same'] + sib('sib') + ['--dump-gas', os.path.join(raw, 'gasA_%s_%s_%d.bin' % (sc, ch.replace(':', ''), time.time_ns()))])
        b = run(raw, 'off_after_%s_%s' % (sc, ch.replace(':', '')), 'twice_s0', sc, ['--no-ttu', '--refit', ch, '--refit-mode', 'apply'])
        print(sc, ch, '| OptiX before', ref(a), 'after', ref(b))
        print('  ', next(l for l in a['_log'].splitlines() if l.startswith('refit ')))


def s0(raw):
    for build in ('twice_s0', 'single_s0'):
        run(raw, 's0_' + build, build, 'tri1', ['--repeat', '2']); print('stage 0', build, 'ok')
    for build in ('sib_s0', 'sibO_s0'):
        for w in WHERE:
            run(raw, 's0_%s_%s' % (build, w), build, 'tri1', ['--repeat', '2', '--refit', 'x:10', '--refit-mode', 'write-all'] + sib(w)); print('stage 0', build, w, 'ok')


def chk(raw):
    for ray, want in (('hit', 1), ('miss', 0)):
        base = [run(raw, 'chk_twice_%s' % ray, 'twice_s1', 'tri1', ['--repeat', '3'], ray) for _ in range(2)]
        single = run(raw, 'chk_single_%s' % ray, 'single_s1', 'tri1', ['--repeat', '3'], ray)
        mask = {k for l in range(32) for k in range(len(base[0]['out'][l])) if base[0]['out'][l][k] != base[1]['out'][l][k]} | {18, 19, 20, 26, 27, 84, 85, 86, 87, 92, 93}
        for build in ('sib_s1', 'sibO_s1'):
            for w in WHERE:
                v = run(raw, 'chk_%s_%s_%s' % (build, w, ray), build, 'tri1', ['--repeat', '3', '--refit', 'x:10', '--refit-mode', 'write-same'] + sib(w), ray)
                dif = [k for l in range(32) for k in range(len(v['out'][l])) if k not in mask and v['out'][l][k] != base[0]['out'][l][k]]
                print(ray, build, w, 'answers', set(answers(v)), 'base', set(answers(base[0])), 'single', set(answers(single)), 'registers differing', sorted(set(dif)), 'cycles', v['launches'][-1]['warp_clk'][0][1] - v['launches'][-1]['warp_clk'][0][0], flush=True)
                if dif or set(answers(v)) != set(answers(base[0])) or any(a[0] != want for a in answers(v)):
                    sys.exit('STOP: variant differs')


def arms(raw, n):
    rows = []
    refs = {}
    for sc, ch in CHANGES:
        old = run(raw, 'ref_old_%s_%s' % (sc, ch.replace(':', '')), 'single_s1', sc, ['--repeat', '1'])
        new = run(raw, 'ref_new_%s_%s' % (sc, ch.replace(':', '')), 'single_s1', sc, ['--repeat', '1', '--refit', ch, '--refit-mode', 'apply'])
        o, w = ref(old), ref(new)
        if answers(old)[0] != o or answers(new)[0] != w or o == w:
            sys.exit('STOP: fresh answers %s %s do not match OptiX %s %s' % (answers(old), answers(new), o, w))
        refs[(sc, ch)] = (o, w)
        print(sc, ch, 'fresh process: old', o, 'new', w, flush=True)

    def classify(a, o, w):
        return 'old' if a == o else 'new' if a == w else 'other %s' % (a,)

    def arm(label, sc, ch, build, extra):
        o, w = refs[(sc, ch)]
        j = run(raw, 'arm_%s' % label.replace(' ', '_').replace(':', ''), build, sc, ['--repeat', str(n), '--refit', ch] + extra)
        c = [classify(a, o, w) for a in answers(j)]
        cyc = sorted(l['warp_clk'][0][1] - l['warp_clk'][0][0] for l in j['launches'])[len(j['launches']) // 2]
        t = {k: c.count(k) for k in sorted(set(c))}
        print('%-44s %s  median cycles %d' % (label, t, cyc), flush=True)
        rows.append(dict(label=label, answers=c, cycles=cyc, file=j['_file']))
    # real OptiX update between two launches of one process (launch 0 sees the old structure)
    for sc, ch in CHANGES:
        o, w = refs[(sc, ch)]
        j = run(raw, 'mid_%s_%s' % (sc, ch.replace(':', '')), 'single_s1', sc, ['--repeat', '4', '--refit', ch, '--refit-mode', 'mid'])
        c = [classify(a, o, w) for a in answers(j)]
        print('OptiX update between launches %s %s: %s' % (sc, ch, c), flush=True)
        rows.append(dict(label='mid %s %s' % (sc, ch), answers=c, file=j['_file']))
    for cc, build in (('no TTUCCTL', 'sib_s1'), ('TTUCCTL', 'sibO_s1')):
        for sc, ch in CHANGES:
            for where in WHERE:
                regions = ['same', 'all'] + (['node', 'leaf'] if sc == 'tri1' else [])
                for reg in regions:
                    arm('%s | %s %s | writer %s | %s' % (cc, sc, ch, where, reg), sc, ch, build, ['--refit-mode', 'write-' + reg] + sib(where))
    json.dump(rows, open(os.path.join(raw, 'arms_summary_%s.json' % time.strftime('%Y%m%dT%H%M%S')), 'x'))


if __name__ == '__main__':
    cmd, raw = sys.argv[1], sys.argv[2]
    os.makedirs(raw, exist_ok=True)
    if cmd == 'arms':
        arms(raw, int(sys.argv[3]) if len(sys.argv) > 3 else 10)
    else:
        dict(offline=offline, s0=s0, chk=chk)[cmd](raw)

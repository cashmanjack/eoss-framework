"""IAS word variation (Task 1 part A; predictions model/predictions_ias_slots.md), IAS group fuse 15 (no 0xC0/0xD0). RTX 6000 Ada, GPU 1 (triton). /dev/shm/t9i builds (ias_variants.py build).
    ias_run.py gate NAME...      stage gate suite for the stage 1 builds (base 'base' or W_40_0 ...): runs each stage 0 twin on hit (tri1) and miss (par:1024:s) first, writes the marker only if all passed
    ias_run.py go OUTDIR NAME... for each variant: base twice and variant once on both scenes (result registers, all 32 lanes must agree), then 30 launches each for session cycles; classes ran | fault | timeout or hang;
                                 health check after a non running outcome (stop everything if it fails). No process matching by name; one process at a time; raw json mode x."""
import json, os, signal, statistics as st, struct, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import variants2_run as v
sys.path.insert(0, os.path.join(v.ROOT, 'ttu', 'config')); import stagegate
D = '/dev/shm/t9i'; v.D = D; WRAP = os.path.join(v.S3, 'run.py'); SCENES = ('tri1', 'par:1024:s')
f32 = lambda u: struct.unpack('<f', struct.pack('<I', u))[0]
def path(name, stage): return '%s/ias_s%d' % (D, stage) if name == 'base' or (name == 'CH1' and stage == 0) else '%s/ias_%s_s%d' % (D, name, stage)
def args(scene, out, rep=1): return ['hit', 'zero', out, '--ias', '--scene', scene, '--warps', '1', '--blocks', '1', '--sms', '0,0', '--repeat', str(rep)]
def gate(names):
    os.makedirs(D + '/out', exist_ok=True)
    for n in names:
        v.preflight('gate ' + n)
        c = stagegate.suite(path(n, 1), [(path(n, 0), args(sc, '%s/out/g_%s_%d.json' % (D, n, k))) for k, sc in enumerate(SCENES)], WRAP, v.ENV)
        print(n, 'stage 0 passed,', c, 'cases', flush=True)
def run_scene(binp, scene, rep):
    jo = '%s/out/ias_%d.json' % (D, time.time_ns()); v.preflight('ias')
    cmd = ['timeout', '-k', '2', '30', v.VENV, WRAP, binp] + args(scene, jo, rep)
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=v.ENV, start_new_session=True)
    try: out, _ = pr.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(pr.pid, signal.SIGKILL); pr.communicate(); return 'timeout or hang', None
    if 'Permission denied' in out or 'No such file' in out or 'refus' in out.lower(): sys.exit('STOP harness error: ' + out[-400:])
    if pr.returncode in (124, 137): return 'timeout or hang', out[-300:]
    if 'ttu_one: no error' in out and 'exit 0' in out:   # IAS builds put per launch addresses in some registers, so 'results same every launch' is 0 for the base too; the masked comparison below handles it
        j = json.load(open(jo)); os.remove(jo); return 'ran', j
    return 'fault', out[-500:]
def decode(j, mask):
    o = j['out']; agree = all(o[l][k] == o[0][k] for l in range(32) for k in range(len(o[0])) if k not in mask)
    h = o[0]; return {'R3': hex(h[3]), 'R6': hex(h[6]), 'R7': hex(h[7]), 'R24': hex(h[24]), 'R25': hex(h[25]), 'R26': hex(h[26]), 'R27': hex(h[27]), 't_R7': f32(h[7]), 'u_R24': f32(h[24]), 'v_R25': f32(h[25]), 'lanes_agree': agree}
def cyc(j): return [l['ms'] for l in j['launches']]   # IAS builds: the warp_clk columns are not clock values here (register layout), so the launch time in ms (cuda events, one warp) is the session proxy
def health():
    c, j = run_scene(path('base', 0), 'tri1', 1); time.sleep(2); left = v.compute_pids(); return c == 'ran' and not left, (c, left)
def go(outd, names):
    os.makedirs(outd, exist_ok=True); fn = '%s/ias_wordvary_%s.json' % (outd, time.strftime('%Y%m%dT%H%M%S')); res = {}
    for n in names:
        r = {}; cls = 'ran'; print('=== %s' % n, flush=True)
        for sc in SCENES:
            cb, jb = run_scene(path('base', 1), sc, 1); cb2, jb2 = run_scene(path('base', 1), sc, 1)
            if cb != 'ran' or cb2 != 'ran': sys.exit('STOP base failed: %s %s' % (cb, cb2))
            cv, jv = run_scene(path(n, 1), sc, 1)
            if cv != 'ran': cls = cv; r[sc] = {'class': cv, 'text': str(jv)[-300:]}; break
            a, b, c = jb['out'], jb2['out'], jv['out']; mask = {k for l in range(32) for k in range(len(a[l])) if a[l][k] != b[l][k]} | {84, 85, 86, 87}
            diffcols = sorted({k for l in range(32) for k in range(len(a[l])) if k not in mask and a[l][k] != c[l][k]})
            cbm = run_scene(path('base', 1), sc, 30); cvm = run_scene(path(n, 1), sc, 30)
            r[sc] = {'base': decode(jb, mask), 'variant': decode(jv, mask), 'differing_columns': diffcols, 'cycles_base': round(st.median(cyc(cbm[1])), 4), 'cycles_variant': round(st.median(cyc(cvm[1])), 4) if cvm[0] == 'ran' else cvm[0]}
            print(n, sc, 'base', {k: r[sc]['base'][k] for k in ('R3', 't_R7', 'u_R24', 'v_R25')}, 'variant', {k: r[sc]['variant'][k] for k in ('R3', 't_R7', 'u_R24', 'v_R25', 'lanes_agree')}, 'cols', diffcols, 'cycles', r[sc]['cycles_base'], r[sc]['cycles_variant'], flush=True)
        r['class'] = cls
        if cls != 'ran':
            ok, info = health(); r['health_after'] = {'ok': ok, 'info': str(info)}; print(n, 'OUTCOME', cls, 'health after', ok, info, flush=True)
            if not ok: res[n] = r; json.dump(res, open(fn, 'x')); sys.exit('STOP: health check failed after %s. Tell Jack immediately.' % n)
        res[n] = r
    json.dump(res, open(fn, 'x')); print('raw', fn)
def thr(outd, blocks_list, warps=8, rep=30, rounds=5):
    """Launch time of many warps, one session each (the IAS build has no loop mode): full group (base) and CH1 alternately, hit ray (tri1), launch ms per launch (median of rep launches), per block count."""
    os.makedirs(outd, exist_ok=True); fn = '%s/ias_thr_%s.json' % (outd, time.strftime('%Y%m%dT%H%M%S')); res = {}
    for B in blocks_list:
        for rd in range(rounds):
            for n in (('base', 'CH1') if rd % 2 == 0 else ('CH1', 'base')):
                jo = '%s/out/thr_%d.json' % (D, time.time_ns()); v.preflight('thr')
                cmd = ['timeout', '-k', '2', '30', v.VENV, WRAP, path(n, 1), 'hit', 'zero', jo, '--ias', '--scene', 'tri1', '--warps', str(warps), '--blocks', str(B), '--repeat', str(rep)]
                pr = subprocess.run(cmd, capture_output=True, text=True, env=v.ENV)
                if pr.returncode or 'ttu_one: no error' not in pr.stdout: sys.exit('STOP thr %s %d: %s' % (n, B, (pr.stdout + pr.stderr)[-600:]))
                j = json.load(open(jo)); os.remove(jo); ms = st.median(l['ms'] for l in j['launches'][1:]); res.setdefault('%d/%s' % (B, n), []).append(ms)
                print('blocks %d %-5s launch %.4f ms ran %s' % (B, n, ms, sorted({l['ran'] for l in j['launches']})), flush=True)
    json.dump(res, open(fn, 'x')); print('raw', fn)
if __name__ == '__main__':
    if sys.argv[1] == 'thr': thr(sys.argv[2], [int(x) for x in sys.argv[3:]]); sys.exit()
    if sys.argv[1] == 'gate': gate(sys.argv[2:])
    else: go(sys.argv[2], sys.argv[3:])

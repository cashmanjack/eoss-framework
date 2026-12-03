"""TPC sharing study: shared run helpers. Own encoder builds only (build_patch --emit); every build must pass check_seq; stage 0 before stage 1;
every TTU launch under run.py (timeout -k 2 30), GPU 1, only when no compute process exists on any GPU. Any fault, hang or wrong result stops. Raw files are new, timestamped."""
import json, os, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3'); VENV = os.path.expanduser('~/eoss/.venv/bin/python')
HOST = '/dev/shm/tps/h/setup3'; B = '/dev/shm/tps/b'; RAW = os.path.join(ROOT, 'notes', 'tpcshare')
ENV = dict(os.environ, TTU_GPU='1', CUDA_HOME=os.path.expanduser('~/opt/cuda-12.8'))
ENV.pop('CUDA_VISIBLE_DEVICES', None)
ENV['PATH'] = ENV['CUDA_HOME'] + '/bin:' + ENV['PATH']
ENV['LD_LIBRARY_PATH'] = ENV['CUDA_HOME'] + '/lib64:' + ENV.get('LD_LIBRARY_PATH', '')
BASE_FLAGS = ['--clock', '--regs', '96', '--max-out', '93']
NSM = 142
med = st.median


def stamp(): return time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (time.time_ns() // 1000 % 1000000)


def idle():
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip(): sys.exit('STOP: GPU not empty or nvidia-smi failed: %r %r' % (r.stdout, r.stderr))


def build(name, stage, flags):
    out = '%s/%s_s%d' % (B, name, stage)
    p = subprocess.run([VENV, os.path.join(S3, 'build_patch.py'), '--stage', str(stage), '--bin', HOST, '--emit', '--out', out] + flags, capture_output=True, text=True, env=ENV)
    if p.returncode: sys.exit(p.stdout + p.stderr)
    for f in ('setup3_dev.ptx', 'words.txt'):
        if not os.path.exists(os.path.join(B, f)): os.link(os.path.join(os.path.dirname(HOST), f), os.path.join(B, f))
    c = subprocess.run([VENV, os.path.join(S3, 'check_seq.py'), out], capture_output=True, text=True, env=ENV)
    if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s%s' % (out, c.stdout[-3000:], c.stderr[-2000:]))
    return out


def go(binp, tag, extra, ray='hit', blocks_ran=None):
    idle()
    out = os.path.join(RAW, '%s_%s.json' % (tag, stamp()))
    assert not os.path.exists(out)
    p = subprocess.run([VENV, os.path.join(S3, 'run.py'), binp, ray, 'zero', out] + extra, capture_output=True, text=True, env=ENV, timeout=90)
    ok = p.returncode == 0 and 'exit 0' in p.stdout and 'ttu_one: no error' in p.stdout
    if ok:
        j = json.load(open(out))
        if blocks_ran is not None: ok = all(l['ran'] == blocks_ran for l in j['launches'])
    if not ok: sys.exit('STOP (fault, hang, wrong exit or missing blocks) %s:\n%s\n%s' % (tag, p.stdout[-3000:], p.stderr[-2000:]))
    j['_file'] = out
    return j


def cyc(l): return [e - s for s, e in l['warp_clk']]


def hit_miss_check(basep, varp, tag, extra=()):
    """The variant against the plain emit build on a hit ray (tri1) and a miss ray (par:1024:s): all stored result registers (base run twice masks run to run words) and session cycles."""
    res = {}
    for scene, wanthit in (('tri1', 1), ('par:1024:s', 0)):
        a = ['--scene', scene, '--warps', '1', '--repeat', '3']; one = ['--blocks', '1', '--sms', '0,0']
        j1 = go(basep, tag + '_basea', a, blocks_ran=1); j2 = go(basep, tag + '_baseb', a, blocks_ran=1)
        v = go(varp, tag + '_var', a + (one if '_s' in varp else []) + list(extra(scene) if callable(extra) else extra), blocks_ran=1)
        mask = {k for l in range(32) for k in range(96) if j1['out'][l][k] != j2['out'][l][k]} | {18, 19, 20, 22, 23, 24, 25, 84, 85, 86, 87, 92, 93}   # 92:93 = the harness input pointer (moves with other allocations)
        dif = sorted({k for l in range(32) for k in range(96) if k not in mask and j1['out'][l][k] != v['out'][l][k]})
        hit = int(str(v['out'][0][3]), 0) if isinstance(v['out'][0][3], str) else v['out'][0][3]
        r = dict(scene=scene, optix_hit=v['ref'][0]['hit'], hit_reg=hit, differing=dif, cycles_base=med([c for l in j1['launches'] for c in cyc(l)]), cycles_var=med([c for l in v['launches'] for c in cyc(l)]))
        print('  hit/miss check', tag, r, flush=True)
        if dif or v['ref'][0]['hit'] != wanthit or (hit & 1) != wanthit: sys.exit('STOP: wrong result in variant %s' % tag)
        res[scene] = r
    return res

"""Sawtooth_1 runner. Run with the eoss venv python, `set -o pipefail`, never piped into a following stage.
    saw_run.py gate              stage 0 suite for both kernels (plain light and per ray start): writes the marker for each stage 1 file
    saw_run.py g9                one warp, hit ray (tri1) and miss ray (par:1024:s): plain kernel against start kernel with the root as start word
    saw_run.py probe             one warp on the 8 M soup: start kernel from the root, then from depth 2 subtree roots
    saw_run.py run TAG ARM...    one process on the 8 M soup with every ray of F448 (SAW_W, SAW_REPS from the environment)
Raw files: /dev/shm/saw/raw, timestamped, never overwritten."""
import json, os, struct, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import stagegate  # noqa: E402
S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3'); WRAP = S3 + '/run.py'
TOP = '/dev/shm/saw'; B = TOP + '/b'; RAW = TOP + '/raw'; DATA = TOP + '/data'
ENV = dict(os.environ, TTU_GPU='1', CUDA_HOME=os.path.expanduser('~/opt/cuda-12.8'))
SOUP = 'soup:8000000'
SETUP = ['--gopaque', '--warps', '1', '--blockrays', '--slim', '--loop', '--blocks', '1', '--quick', '--outer', '1', '--coal', '--ray32']


def stamp(): return time.strftime('%Y%m%dT%H%M%S') + '_%d' % (time.time_ns() % 1000000)


def rayfile(name, rays):
    f = '%s/%s.bin' % (RAW, name)
    if not os.path.exists(f):
        with open(f, 'xb') as h: h.write(b''.join(struct.pack('<8f', *r) for r in rays))
    return f


def named():
    return {'hit': rayfile('rays_hit', [(0, 0, -1, 0, 0, 0, 1, 1e16)] * 32),
            'par': rayfile('rays_par', [(0, 0, -2, 0, 0, 0, 1, 1e16)] * 32),
            'soup32': rayfile('rays_soup32', [struct.unpack('<8f', open(DATA + '/f_rand_rays.bin', 'rb').read(1024)[32 * i:32 * i + 32]) for i in range(32)])}


def one(binp, rays, scene, label, saw=None):
    out = '%s/%s_%s.json' % (RAW, label, stamp())
    env = dict(ENV)
    if saw: env.update(saw)
    p = subprocess.run([sys.executable, WRAP, binp, 'file:' + rays, 'zero', out, '--scene', scene] + SETUP, env=env, capture_output=True, text=True, timeout=120)
    lines = [x for x in p.stdout.splitlines() if x.startswith('SAW') or x.startswith('sha256') or x.startswith('exit') or x.startswith('GPU ')]
    print(label, '\n  ' + '\n  '.join(lines), flush=True)
    if p.returncode: sys.exit('STOP %s: exit %d\n%s\n%s' % (label, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    return out


def gate():
    n = named()
    for kind in ('base', 'start'):
        s0, s1 = B + '/%s_s0' % kind, B + '/%s_s1' % kind
        cases = [(s0, ['file:' + n[r], 'zero', '%s/s0_%s_%s_%s.json' % (RAW, kind, r, stamp()), '--scene', sc] + SETUP) for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s'), ('soup32', 'soup:100000'))]
        k = stagegate.suite(s1, cases, WRAP, env=ENV)
        print('gate %s: stage 0 %d cases passed, marker for %s' % (kind, k, stagegate.sha(s1)[:12]), flush=True)


def probe_lines(path):
    return [json.loads(x) for x in open(path)]


def g9():
    n = named()
    for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s')):
        got = {}
        for kind in ('base', 'start'):
            saw = {'SAW_ARMS': 'probe', 'SAW_RAYS': n[r], 'SAW_OUT': '%s/g9_%s_%s_%s.jsonl' % (RAW, kind, r, stamp())}
            if kind == 'base': saw['SAW_BASE'] = '1'
            one(B + '/%s_s1' % kind, n[r], sc, 'g9run_%s_%s' % (kind, r), saw)
            got[kind] = probe_lines(saw['SAW_OUT'])
        a, b = got['base'], got['start']
        diff = sum(x['words'][:3] != y['words'][:3] for x, y in zip(a, b))
        wrong = sum(bool(x['words'][0]) != bool(x['optix'][0]) or (x['optix'][0] and (x['words'][1] & 0x1fffffff, x['words'][2] & 0x7fffffff) != (x['optix'][1], x['optix'][2])) for x in b)
        print('G9 %s: lanes with different result words %d of 32; start kernel against OptiX wrong %d; lane 0 base %s start %s optix %s' % (r, diff, wrong, a[0]['words'], b[0]['words'], b[0]['optix']), flush=True)
        if diff or wrong: sys.exit('STOP G9 differs')


def probe():
    n = named()
    for tag, spec in (('root', None), ('sub', ','.join(str(i % 144) for i in range(32))), ('sub2', ','.join(str(32 + 3 * i) for i in range(32)))):
        saw = {'SAW_ARMS': 'probe', 'SAW_RAYS': n['soup32'], 'SAW_OUT': '%s/probe_%s_%s.jsonl' % (RAW, tag, stamp()), 'SAW_SEED': '99'}
        if spec: saw['SAW_PROBE'] = spec
        one(B + '/start_s1', n['soup32'], SOUP, 'proberun_%s' % tag, saw)
        L = probe_lines(saw['SAW_OUT'])
        same = sum(bool(x['words'][0]) == bool(x['optix'][0]) and (not x['optix'][0] or x['words'][1] & 0x1fffffff == x['optix'][1]) for x in L)
        print('probe %s: hits %d, agree with the whole tree answer %d of 32, rounds left min %d' % (tag, sum(bool(x['words'][0]) for x in L), same, min(x['words'][3] for x in L)), flush=True)


def warp():
    """the whole algorithm on one warp (32 soup rays), every depth, against OptiX"""
    n = named()
    saw = {'SAW_ARMS': 'ox_nat nat saw:0:0:none saw:1:0:saw saw:2:0:saw saw:3:0:saw', 'SAW_RAYS': n['soup32'], 'SAW_OUT': '%s/warp_%s.jsonl' % (RAW, stamp()), 'SAW_SEED': '99', 'SAW_W': '1', 'SAW_REPS': '1'}
    one(B + '/start_s1', n['soup32'], SOUP, 'warp', saw)
    for L in probe_lines(saw['SAW_OUT']): print(L)
    if any(L.get('wrong') or L.get('unfinished') for L in probe_lines(saw['SAW_OUT'])): sys.exit('STOP wrong rays')


def run(tag, arms):
    n = named()
    saw = {'SAW_ARMS': ' '.join(arms), 'SAW_RAYS': DATA + '/f_rand_rays.bin', 'SAW_REF': DATA + '/f_rand_ref.bin', 'SAW_OUT': '%s/run_%s_%s.jsonl' % (RAW, tag, stamp()), 'SAW_SEED': '99'}
    one(B + '/start_s1', n['soup32'], SOUP, 'saw_%s' % tag, saw)
    for L in probe_lines(saw['SAW_OUT']):
        if L.get('wrong') or L.get('unfinished') or L.get('differ'): sys.exit('STOP wrong rays: %s' % L)
    print('raw', saw['SAW_OUT'])


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'gate': gate, 'g9': g9, 'probe': probe, 'warp': warp}.get(sys.argv[1], lambda: run(sys.argv[2], sys.argv[3:]))()

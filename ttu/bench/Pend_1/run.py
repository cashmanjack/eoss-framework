"""Pending list overflow (predictions: model/predictions_pend1.md). Hand built custom primitive trees in which EVERY child box holds the ray's origin, so all
entry distances tie and children are visited in slot order. GPU 1.

    run.py build                    timing (warm, second session timed) and resume word (--emit) checked builds under /dev/shm/pend1 (no GPU run)
    run.py geom RAW
    run.py time RAW STAGE NAME...   nothing hit; NAME = <f|l><M>k<K> (M levels of K child nodes, the continuation first or last in slot order) | e<K> (root, 12 child nodes, K entered)
    run.py words RAW STAGE NAME...  every side leaf is hit; one session per candidate, all returned words logged
    run.py fit RAW | read RAW       CPU"""
import glob, json, os, re, statistics as st, struct, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEM = os.path.join(HERE, '..', 'Trav_sem')
sys.path.insert(0, SEM)
import trees  # noqa: E402
import resume_model as RM  # noqa: E402
import run as T2  # noqa: E402
from trees import Leaf, Node  # noqa: E402

TOP = '/dev/shm/pend1'
SCENE = 'boxov:2048'
BIG = ((8, 240), (96, 230), (96, 160))
RAY = ((0.0, 0.0, 0.0), 0.0, (1.0, 0.0, 0.0), 1e16)   # origin = grid face 128 on every axis: inside BIG, HITBOX
HITBOX = ((120, 136), (120, 136), (120, 136))
MISSBOX = ((20, 30), (220, 230), (96, 160))


def tree(name, hit):
    """Labels are given in slot order of a depth first walk = the expected candidate order."""
    lab = [0]

    def leaf():
        l = lab[0]; lab[0] += 1
        return Leaf(HITBOX if hit else MISSBOX, l)

    def side():
        return Node(leaf(), box=BIG)
    m = re.fullmatch(r'e(\d+)', name)
    if m:
        k = int(m[1])
        far = ((200, 240), (96, 230), (96, 160))   # box ahead of the origin but only to be MISSED below
        miss_node = lambda: Node(Leaf(MISSBOX, lab_next()), box=((8, 240), (200, 230), (96, 160)))

        def lab_next():
            l = lab[0]; lab[0] += 1
            return l
        return Node(*([side() for _ in range(k)] + [miss_node() for _ in range(12 - k)]), box=BIG)
    m = re.fullmatch(r'([fl])(\d+)k(\d+)', name)
    where, M, K = m[1], int(m[2]), int(m[3])

    def level(d):
        if d == M:
            return Node(leaf(), box=BIG)
        if where == 'f':
            cont = level(d + 1)
            return Node(cont, *[side() for _ in range(K - 1)], box=BIG)
        sides = [side() for _ in range(K - 1)]
        return Node(*sides, level(d + 1), box=BIG)
    return level(0)


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    host = TOP + '/setup3'
    T2.sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', host, os.path.join(T2.S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
    T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', os.path.join(T2.S3, 'setup3_aabb_dev.cu')])
    open(TOP + '/words.txt', 'w').write(' '.join(T2.words_of('none')) + '\n')
    for kind, flags in (('time', ['--remap', '--compact-out', '--twice', '--clock']), ('words', ['--emit', '--clock'])):
        for stage in (0, 1):
            b = '%s/%s_s%d' % (TOP, kind, stage)
            T2.sh([T2.VENV, os.path.join(T2.S3, 'build_patch.py'), '--stage', str(stage), '--bin', host, '--out', b] + flags)
            out = T2.sh([T2.VENV, os.path.join(T2.S3, 'check_seq.py'), b])
            assert 'ALL PASS' in out.strip().splitlines()[-1], out
            print(kind, 'stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    open(TOP + '/ray.bin', 'wb').write(struct.pack('<8f', *RAY[0], RAY[1], *RAY[2], RAY[3]) * 32)


def go(binp, out, extra):
    p = subprocess.run([T2.VENV, os.path.join(T2.S3, 'run.py'), binp, 'file:' + TOP + '/ray.bin', 'zero', out, '--aabb', '--scene', SCENE, '--warps', '1'] + extra,
                       capture_output=True, text=True, env=T2.ENV)
    log = p.stdout + p.stderr
    open(out[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log:
        sys.exit('STOP: run failed (%s)\n%s' % (out, log[-3000:]))
    return json.load(open(out)), log


def run(kind, raw, stage, names):
    g = json.load(open(TOP + '/geom.json'))
    for name in names:
        hit = kind == 'words'
        t = tree(name, hit)
        f = '%s/%s_%s.patch' % (TOP, kind, name)
        open(f, 'wb').write(trees.patch_file(t, g['root_off'], g['rec_off']))
        o = T2.stamp(raw, 's%d_%s_%s' % (stage, kind, name))
        extra = ['--gas-patch-late' if hit else '--gas-patch', f, '--dump-gas', o[:-5] + '.gas']
        if hit:
            extra += ['--resume', '200'] + (['--cands', '3'] if stage else ['--no-ttu'])
        else:
            extra += ['--repeat', '30' if stage else '2']
        j, log = go('%s/%s_s%d' % (TOP, kind, stage), o, extra)
        if not (hit and not stage):
            trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), t)
        if not hit:
            assert all(x[0] == 0 for x in j['islog']), 'the ray is not missing every leaf'
            assert 'ttu_one: no error' in log, o
        elif stage:
            c = j['cands']
            if j['cands_status'] != 'no error' or not all(r['finished'] == 32 for r in c) or not all(r['lanes'] == c[0]['lanes'] for r in c):
                sys.exit('STOP: ' + o)
        print(name, kind, 'stage', stage, 'ok', flush=True)


def latest(raw, kind, name):
    f = sorted(glob.glob('%s/s1_%s_%s_2*.json' % (raw, kind, name)))
    return json.load(open(f[-1])) if f else None


def fit(raw):
    def lat(n):
        j = latest(raw, 'time', n)
        return st.median([e - s for l in j['launches'][1:] for s, e in l['warp_clk']]) if j else None
    for w in 'fl':
        print('chain, continuation', {'f': 'FIRST', 'l': 'LAST'}[w])
        Ms = sorted({int(re.search(r'_%s(\d+)k' % w, f)[1]) for f in glob.glob('%s/s1_time_%s*k*.json' % (raw, w))})
        prev = None
        for K in range(1, 13):
            y = [(M, lat('%s%dk%d' % (w, M, K))) for M in Ms]
            y = [(M, v) for M, v in y if v is not None]
            if len(y) < 2:
                continue
            s, i = np.polyfit(*zip(*y), 1)
            print('  K=%2d per level %7.1f intercept %6.0f  %s%s' % (K, s, i, ['%d:%d' % (M, v) for M, v in y], '' if prev is None else '  step %.1f' % (s - prev)))
            prev = s
    y = [lat('e%d' % k) for k in range(1, 13)]
    print('root with 12 child nodes, K entered:', y, 'steps', [b - a for a, b in zip(y, y[1:]) if a and b])


def read(raw):
    names = sorted({re.search(r's1_words_(.+)_2\d{7}T', f)[1] for f in glob.glob(raw + '/s1_words_*.json')}, key=lambda n: (n[0], len(n), n))
    for name in names:
        j = latest(raw, 'words', name)
        t = tree(name, True)
        g, root_off = int(j['gas'], 16) & 0xffffffff, int(j['root_off'], 16)
        order, par, slot, recs = *RM.index(t), trees.compile_tree(t)[1]
        m = re.fullmatch(r'e(\d+)', name)
        want = list(range(int(m[1]) if m else len(recs)))   # slot order; e<K>: only the entered children hold hit leaves
        w = j['cands'][0]['lanes'][0]
        A = [w[i:i + 13] for i in range(0, len(w), 13)]
        got, rows = [], []
        for a in A:
            if a[0]:
                off = ((((a[4] << 32) | a[3]) * 8) - int(j['gas'], 16) - 384) // 8
                got += recs[off: off + (a[2] & 63)]
            rest = want[len(got):]
            words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]
            first = next((hi for lo, hi in words if lo or hi), 0)
            res = []
            for climb in (False, True):
                try:
                    out, kinds = RM.decode(words, (RAY[0], RAY[1], RAY[2], RAY[3]), (order, par, slot), recs, g, root_off, climb)
                except (ValueError, AssertionError, IndexError) as e:
                    out, kinds = None, 'error'
                res.append((out == rest, kinds))
            rows.append((len(got), first >> 31, res[0][0], res[1][0], res[0][1], len(rest)))
        bit = [i for i, r in enumerate(rows) if r[1] and r[5]]
        need = [i for i, r in enumerate(rows) if not r[2]]
        print('%-8s candidates %3d in slot order %s | answers %3d | bit 31 set %3d | list alone fails %3d | list+climb-if-bit31 fails %3d | shapes %s' % (
            name, len(got), got == want, len(rows), len(bit), len(need), sum(not (r[3] if r[1] else r[2]) for r in rows),
            ' '.join(sorted({r[4] + ('*' if r[1] else '') for r in rows}))))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    elif cmd == 'fit':
        fit(sys.argv[2])
    elif cmd == 'read':
        read(sys.argv[2])
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'geom':
            o = T2.stamp(raw, 'geom')
            go(TOP + '/time_s0', o, ['--no-ttu', '--dump-gas', o[:-5] + '.gas'])
            d = open(o[:-5] + '.gas', 'rb').read()
            j = dict(root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0], size=len(d)); json.dump(j, open(TOP + '/geom.json', 'w'))
            print(j, 'node capacity', (j['size'] - j['root_off']) // 128)
        else:
            run(cmd, raw, int(sys.argv[3]), sys.argv[4:])

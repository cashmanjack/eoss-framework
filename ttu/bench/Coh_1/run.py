"""L1 traffic against ray coherence (predictions: model/predictions_coh1.md). Own encoder TTU group (build_patch --emit, T8 flags), one session per ray on an
OPAQUE triangle soup, so the unit does the whole closest hit search itself. 20 warps (640 rays) per SM. Every ray of every running block is checked against OptiX. GPU 1.

    run.py build | s0 | chk | first
    run.py go NAME     timing and ncu (sector and bank passes) for every level and placement
    run.py report FILE"""
import glob, json, os, struct, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare'))
sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
import common as C  # noqa: E402
from t3 import T8, blocks  # noqa: E402
from t9 import GROUPS, rows  # noqa: E402
from run import words_of  # noqa: E402

TOP = '/dev/shm/coh1'
C.HOST = TOP + '/h/setup3'; C.B = TOP + '/b'; C.RAW = os.path.join(C.ROOT, 'notes', 'coh1')
SCENE = ['--scene', 'soup:200000', '--gopaque']
W, NSM, REP = 20, 142, 6
LEVELS = [0.0, 0.003, 0.02, 0.1, 0.4, 1.0]    # spread s; 1.0 = fully random
PLACE = [('solo', '0,0'), ('sib', '0,1'), ('other', '0,2')]


def rays(s):
    """640 rays: origin o0 + s U, aimed at target t0 + s V (U, V uniform in the cube [-1, 1]^3); s = 0: all identical. s = 1: independent uniform origin and target."""
    g = np.random.default_rng(777)
    o0, t0 = np.array([0.13, -0.21, -1.4]), np.array([-0.07, 0.11, 0.2])
    U, V = g.uniform(-1, 1, (640, 3)), g.uniform(-1, 1, (640, 3))
    o = (o0 * (1 - s) + s * U); t = (t0 * (1 - s) + s * V)
    d = t - o; d /= np.linalg.norm(d, axis=1)[:, None]
    return np.column_stack([o, np.zeros(640), d, np.full(640, 1e16)]).astype('<f4')


def rayfile(s):
    """Every block gets the same 640 rays, block b rotated by b warps (same work on every SM, not the same ray on the same lane at the same time)."""
    f = '%s/rays_%g.bin' % (TOP, s)
    if not os.path.exists(f):
        r = rays(s)
        open(f, 'xb').write(b''.join(np.roll(r, -32 * 7 * b, axis=0).tobytes() for b in range(NSM)))
    return 'file:' + f


def build():
    for d in (TOP + '/h', TOP + '/b'):
        os.makedirs(d, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    S3 = C.S3
    C.ENV.update(); env = C.ENV
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', C.HOST, S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=env)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/h/setup3_dev.ptx', S3 + '/setup3_dev.cu'], check=True, env=env)
    open(TOP + '/h/words.txt', 'w').write(' '.join(words_of('none')) + '\n')
    for n, st, fl in (('base', 1, C.BASE_FLAGS), ('t8', 0, T8), ('t8', 1, T8)):
        print(C.build(n, st, fl), 'check_seq ALL PASS')


def b(name, st):
    return '%s/%s_s%d' % (C.B, name, st)


def verify(j, ref_file, ncheck_blocks):
    """Every ray of every running block against OptiX: hit flag, primitive, and distance (TTU returns -t)."""
    ref = np.fromfile(ref_file, dtype='<u4').reshape(-1, 8)
    out = np.fromfile(ref_file[:-4] + '.final', dtype='<u4').reshape(-1, 14)
    ran = [x['block'] for x in j['launches'][-1]['per_block']]
    assert len(ran) == ncheck_blocks
    nh = 0
    for bl in ran:
        o, r = out[bl * 640: (bl + 1) * 640], ref[bl * 640: (bl + 1) * 640]
        hit = o[:, 0] & 1
        t = -o[:, 4].view('<f4') if False else np.abs(o[:, 4].view('<f4'))
        rt = r[:, 1].view('<f4')
        h = r[:, 0] == 1
        bad = (hit != r[:, 0]).sum() + (o[h, 3] != r[h, 2]).sum() + (np.abs(t[h] - rt[h]) > 1e-5 * np.maximum(1, rt[h])).sum()
        if bad:
            sys.exit('STOP: %d result mismatches against OptiX in block %d (%s)' % (bad, bl, j['_file']))
        nh += int(h.sum())
    return nh / (640 * len(ran))


def launch(tag, s, sms, g=None, stage=1, warps=W, rep=REP):
    nb = len(set(sms.split(',')))
    final = '%s/%s_%s' % (C.RAW, tag, C.stamp())
    ex = SCENE + ['--warps', str(warps), '--blocks', str(NSM), '--blockrays', '--repeat', str(rep), '--sms', sms]
    if warps != W:
        raise ValueError
    ex += ['--dump-ref', final + '.ref', '--dump-final', final + '.final']
    csvf = None
    if g:
        csvf = final + '.csv'
        ex += ['--ncu', GROUPS[g] + ',profiler__replayer_passes', '--ncu-out', csvf]
    j = C.go(b('t8', stage), tag, ex, ray=rayfile(s), blocks_ran=nb)
    if stage:
        j['hitfrac'] = verify(j, final + '.ref', nb)
    if g:
        r = rows(csvf)
        assert len(r) == rep, csvf
        j['ncu'] = {k: C.med([x[k] for x in r[1:]]) for k in r[0]}
    return j


def span(j):
    out = {}
    for p in blocks(j):
        for sm, x in p.items():
            out.setdefault(sm, []).append(max(e for _, e in x['warp_clk']) - min(s for s, _ in x['warp_clk']))
    return {k: C.med(v) for k, v in out.items()}


def overlap(j):
    ov = []
    for p in blocks(j):
        if len(p) == 2:
            g = [(min(s for s, _ in x['gt']), max(e for _, e in x['gt'])) for x in p.values()]
            ov.append(max(0, min(g[0][1], g[1][1]) - max(g[0][0], g[1][0])) / max(g[0][1] - g[0][0], g[1][1] - g[1][0]))
    return C.med(ov) if ov else None


def go(name):
    res = []
    for rep in range(3):
        for s in LEVELS:
            for where, sms in PLACE:
                # timing without the profiler, then the two single pass counter groups
                for g in (None, 'sec', 'bank'):
                    if g == 'bank' and rep:
                        continue
                    j = launch('%s_%s_%g_%s_r%d' % (name, where, s, g or 'time', rep), s, sms, g)
                    res.append(dict(s=s, where=where, rep=rep, group=g or 'time', span=span(j), overlap=overlap(j), hit=j['hitfrac'], counts=j.get('ncu'), file=j['_file']))
            print('rep %d level %g done' % (rep, s), flush=True)
    f = os.path.join(C.RAW, '%s_summary_%s.json' % (name, C.stamp()))
    json.dump(res, open(f, 'x'))
    report(f)


def report(f):
    res = json.load(open(f))
    peaks = json.load(open(sorted(glob.glob(os.path.join(C.ROOT, 'notes', 'tpcshare', 't9_replay_*.json')))[-1]))['peak']
    P = peaks['l1tex__t_sectors']; PB = peaks['l1tex__data_bank_reads']
    med = C.med
    print('peaks per cycle per L1: %.2f sectors, %.1f bank reads' % (P, PB))
    print('s      place  hit  | rays/kcycle/SM  aggregate(SMs) overlap | unit sectors/ray  all sectors/ray | busiest L1: sectors %peak, unit only %peak, bank %peak')
    solo = {}
    for s in LEVELS:
        for where, _ in PLACE:
            T = [x for x in res if (x['s'], x['where'], x['group']) == (s, where, 'time')]
            S = [x for x in res if (x['s'], x['where'], x['group']) == (s, where, 'sec')]
            B = [x for x in res if (x['s'], x['where'], x['group']) == (s, where, 'bank')]
            sp = med([med(list(x['span'].values())) for x in T])
            if where == 'solo':
                solo[s] = sp
            agg = med([sum(solo[s] / v for v in x['span'].values()) for x in T])
            n = len(T[0]['span']); R = 640 * n
            c = lambda x, k: x['counts'][k]
            unit = med([(c(x, 'l1tex__t_sectors.sum') - c(x, 'l1tex__t_sectors_pipe_lsu.sum') - c(x, 'l1tex__t_sectors_pipe_tex.sum')) / R for x in S])
            alls = med([c(x, 'l1tex__t_sectors.sum') / R for x in S])
            spS = med([med(list(x['span'].values())) for x in S])
            u = 100 * med([c(x, 'l1tex__t_sectors.max') for x in S]) / spS / P
            ub = 100 * (unit * 640 / spS) / P
            bank = 100 * med([c(x, 'l1tex__data_bank_reads.max') / med(list(x['span'].values())) for x in B]) / PB
            print('%-6g %-6s %.2f | %8.2f %14.2f %8s | %10.1f %14.1f | %8.1f %8.1f %8.1f' % (s, where, T[0]['hit'], 1000 * 640 / sp, agg, '%.2f' % med([x['overlap'] for x in T]) if where != 'solo' else '-', unit, alls, u, ub, bank))


if __name__ == '__main__':
    cmd = sys.argv[1]
    os.makedirs(C.RAW, exist_ok=True)
    if cmd == 'build':
        build()
    elif cmd == 's0':
        launch('s0', 1.0, '0,1', stage=0, rep=2); print('stage 0 ok')
    elif cmd == 'chk':
        C.hit_miss_check(b('base', 1), b('t8', 1), 'coh_chk')
    elif cmd == 'first':
        for s in (0.0, 1.0):
            j = launch('first_%g' % s, s, '0,0', rep=1); print('s %g ok, hit fraction %.2f, span %s' % (s, j['hitfrac'], j['launches'][0]['per_block'][0]['warp_clk'][:1]))
    elif cmd == 'go':
        go(sys.argv[2])
    else:
        report(sys.argv[2])

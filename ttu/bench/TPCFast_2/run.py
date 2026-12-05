"""tethys's TPCFast_1 (light loop kernel; predictions: model/predictions_tpc_triton.md) on triton: RTX 6000 Ada, 142 SMs, GPU 1. Same kernels, rays, 20 warps, placements.
Only the grid differs: 72 blocks (block 0 = SM 0, block 71 = SM 1, block 1 = SM 2, as Sus_1/Sus_3). The random ray pool is drawn in tethys's batches of 65 blocks, so the rays are the same.
Stage gate before every stage 1 build; every ray compared with OptiX. Stop at the first fault, hang or wrong result.

    run.py var                  one warp, hit ray (tri1) and miss ray (par:1024:s), all kernels, against OptiX: smallest launch first
    run.py build | pool | gate | first | go | cost
    run.py sum                  the nothing stored per ray build: variant check, then miss on 4 and 16 triangles"""
import importlib.util, os, statistics as st, subprocess, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('run', os.path.join(HERE, '..', 'TPCFast_1', 'run.py')); M = importlib.util.module_from_spec(sp); sys.modules['run'] = M; sp.loader.exec_module(M)
C = M.C
BASE = '/dev/shm/tpcfast6k'
M.TOP = BASE + '/w20'; M.RAW = os.path.join(C.ROOT, 'notes', 'tpcfast_triton'); M.G = 72; M.BLOCK_OF_SM = {0: 0, 1: 71, 2: 1}
M.CASE['tri1'] = ('tri1', 'par', True, 1.0)
MISS = ['miss4', 'miss16', 'miss64', 'miss256']
M.TPC_CASES = [(k, c) for c in MISS for k in M.KIND]
M.COST_CASES = [('same', 'cost_same'), ('new', 'cost_new')]
M.ALL = M.TPC_CASES + M.COST_CASES
VAR = ['tri1', 'miss1024']


def var():
    M.TOP, M.W, M.L = BASE + '/w1', 1, 32
    M.ALL = [(k, c) for k in M.KIND for c in VAR]
    os.makedirs(BASE, exist_ok=True)
    M.build(); M.gate()
    for kind, case in M.ALL:
        x = M.run('var', kind, case, '0,0', repeat=2)
        print('variant %-5s %-8s: %d rays equal OptiX, hit %.2f, sessions %.2f' % (kind, case, x['rays'], x['hit'], x['sessions']), flush=True)


def pool():
    M.G = 65
    M.pool()


def cost():
    res, f = [], '%s/cost_%s.json' % (M.RAW, C.stamp())
    for rep in range(3):
        for kind, case in M.COST_CASES:
            clk = subprocess.Popen(['nvidia-smi', '-i', '1', '--query-gpu=clocks.sm,utilization.gpu', '--format=csv,noheader,nounits', '-lms', '20'], stdout=subprocess.PIPE, text=True)
            try:
                x = M.run('cost_r%d' % rep, kind, case, '0,0', repeat=8)
            finally:
                clk.terminate(); o = clk.communicate(timeout=10)[0]
            busy = [int(l.split(',')[0]) for l in o.split('\n') if l.strip() and int(l.split(',')[1]) > 0]
            res.append(dict(x, rep=rep, clocks=busy))
        print('rep', rep, 'ok', flush=True)
    json.dump(res, open(f, 'x'))
    clocks = [c for x in res for c in x['clocks']]; ck = st.median(clocks)
    print('SM clock while busy (nvidia-smi -i 1, 20 ms samples): median %d MHz, range %d to %d, %d samples' % (ck, min(clocks), max(clocks), len(clocks)))
    for kind, case in M.COST_CASES:
        v = [x['rays'] / x['ms'] / 1000 for x in res if x['kind'] == kind]
        print('%-5s %-10s %8.2f rays/us (%.2f to %.2f)  %8.2f cycles per ray per SM' % (kind, case, st.median(v), min(v), max(v), ck / st.median(v)))


def sums():
    sp2 = importlib.util.spec_from_file_location('tsum', os.path.join(HERE, '..', 'TPCFast_1', 'sum.py')); S = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(S)
    S.stagegate_suite = lambda cases: M.stagegate.suite(S.binp(1), cases, M.WRAP, env=C.ENV)
    CW = [(c, w) for c, w in [(c, 1) for c in VAR] + [(c, 20) for c in ('miss4', 'miss16')]]
    S.build()
    cases = [(S.binp(0), ['file:' + S.rays(c, w), 'zero', '%s/s0_sum_%s_w%d_%s.json' % (M.RAW, c, w, C.stamp())] + S.args(c, w, '0,1', 2)) for c, w in CW]
    print('stage 0 passed, %d cases' % S.stagegate_suite(cases) if False else S.stagegate_suite(cases), flush=True)
    for c, w in CW:
        x = S.run('first', c, w, '0,0', repeat=1)
        print('sum %-8s w %2d ok: %.1f rays/us' % (c, w, x['rays'] / x['ms'] / 1000), flush=True)
    res = [dict(S.run('go%d' % rep, c, 20, s), where=p, rep=rep) for rep in range(3) for c in ('miss4', 'miss16') for p, s in M.PLACES]
    f = '%s/sumsummary_%s.json' % (M.RAW, C.stamp()); json.dump(res, open(f, 'x'))
    for c in ('miss4', 'miss16'):
        r = {p: [x['rays'] / x['ms'] / 1000 for x in res if (x['case'], x['where']) == (c, p)] for p, _ in M.PLACES}
        b = st.median(r['solo'])
        print('%-7s one SM %.1f rays/us (%.1f to %.1f), sibling %.2f (%.2f to %.2f), two TPCs %.2f' % (c, b, min(r['solo']), max(r['solo']), st.median(r['sib']) / b, min(r['sib']) / b, max(r['sib']) / b, st.median(r['other']) / b))


if __name__ == '__main__':
    os.makedirs(M.RAW, exist_ok=True)
    cmd = sys.argv[1]
    dict(var=var, build=M.build, pool=pool, gate=M.gate, first=M.first, go=M.go, cost=cost, sum=sums)[cmd]()

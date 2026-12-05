"""Heaviest Porto warp (F636): our OptiX program with pieces removed (PTX variants in /dev/shm/rgap/abl, rtnn_dev.cu ABL_*), and per instruction counters.
    ablate.py time | counts | source        Same stage gated builds and wrapper as Gap_1/run.py."""
import csv, importlib.util, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('gap', HERE + '/run.py'); G = importlib.util.module_from_spec(sp); sp.loader.exec_module(G)
O, A, TOP = G.O, G.A, G.TOP
VAR = ('A', 'B', 'C', 'D')


def go(label, v, more):
    args = G.qargs('porto', TOP + '/q_porto_heavy.csv', 32) + more + ['--ptx', 'rtnn_dev_abl%s.ptx' % v]
    j = O.invoke(A.binp(G.build_name('porto'), 1), label, args, tolerate=v != 'D')   # exit 4 = results differ, expected for A to C; status and unfinished are still checked
    if v == 'D': G.good(j, label)                      # A to C give wrong neighbors on purpose; the rehost side is still checked in D
    return j


def time():
    res = {v: [] for v in VAR}; ours = []
    for rep in range(5):
        for v in (VAR if rep % 2 == 0 else VAR[::-1]):
            G.warm()
            j = go('abl_%s_r%d' % (v, rep), v, ['--repeat', '9', '--optix-repeat', '11', '--prelaunch'])
            res[v].append(st.median(j['optix_ms'][1:])); ours.append(st.median(j['ttu_ms'][1:]))
            print('ABL', v, rep, 'optix %.4f ours %.4f candidates %d neighbours %d bad %d' % (res[v][-1], ours[-1], j['optix_candidates'], j['optix_neighbours'], j['bad_ours_vs_optix']), flush=True)
    print('MEDIAN ours %.4f ' % st.median(ours) + ' '.join('%s %.4f [%.4f %.4f]' % (v, st.median(res[v]), min(res[v]), max(res[v])) for v in VAR))


def counts():
    for who, v, kern in [('optix', v, 'optixLaunch') for v in VAR] + [('ours', 'D', 'ttu_one')]:
        f = '%s/ablncu_%s%s_%s.csv' % (G.RAW, who, v, O.stamp())
        G.warm()
        go('ablncurun_%s%s' % (who, v), v, ['--repeat', '3', '--optix-repeat', '2', '--ncu', ','.join(G.METRICS), '--ncu-out', f, '--ncu-kernel', kern])
        r = [x for x in csv.reader(l for l in open(f) if l.startswith('"'))]
        m = {k: float(r[-1][c].replace(',', '')) for c, k in enumerate(r[0]) if k.endswith('.sum') or k == 'gpc__cycles_elapsed.max'}
        print('COUNT %-5s %s cycles %.0f warp_inst %.0f active %.2f' % (who, v, m['gpc__cycles_elapsed.max'], m['smsp__inst_executed.sum'], m['smsp__thread_inst_executed.sum'] / m['smsp__inst_executed.sum']), flush=True)


def source():
    for who, kern in (('ours', 'ttu_one'), ('optix', 'optixLaunch')):
        f = '%s/src_%s_%s.ncu-rep' % (G.RAW, who, O.stamp())
        G.warm()
        go('srcrun_%s' % who, 'D', ['--repeat', '3', '--optix-repeat', '2', '--ncu-rep', f, '--ncu-kernel', kern])
        print('SOURCE', who, f, flush=True)


if __name__ == '__main__':
    dict(time=time, counts=counts, source=source)[sys.argv[1]]()

"""BITTU counts on the checked kNN stage 1 builds (counts only; its timing is one warp only and is not used): per round of each input, the first 16 blocks (2,048 queries,
or all) of the round's active queries. After run.py gate.    /usr/bin/python3 bittu.py"""
import importlib.util, json, os, re, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('r', os.path.join(HERE, 'run.py')); R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
A, O = R.A, R.O


def parse(rep):
    regs, rec = None, {}
    for line in open(rep):
        if regs is None and 'result registers:' in line: regs = [int(x[1:]) for x in line.split('result registers:')[1].split()]
        if line.startswith('  thread '):
            w = line.split(); t, k = int(w[1]), int(w[3]); i = w.index('res'); res = w[i + 1:w.index('masks')]
            r3, r33 = int(res[regs.index(3)], 16), int(res[regs.index(33)], 16)
            rec.setdefault((t // 32, k), []).append((r33 & 0x3f) if (r33 >> 25) == 0x50 and r3 != 0 else 0)
    return rec


b = subprocess.run(['bash', A.ROOT + '/bittu/compute/build.sh', R.TOP + '/bittu'], capture_output=True, text=True, env=dict(O.ENV, BITTU_EXTRA='-DBITTU_INST=512'))
if b.returncode: sys.exit(b.stdout[-2000:] + b.stderr[-3000:])
out = []
for n, s in R.SETS.items():
    Q = R.sets_load(n, 'q'); rd = 0
    while True:
        pr = R.prog_round('full', n, rd + 1)
        if pr is None: break
        rd += 1; r, act = pr[0], pr[1]
        blocks = min(16, (len(act) + R.LANES - 1) // R.LANES)
        q = Q[act[np.arange(blocks * R.LANES) % len(act)]]
        qf = '%s/qb_%s.csv' % (R.TOP, n); np.savetxt(qf, q, fmt='%.9g', delimiter=',')
        rep = '%s/bittu_%s_r%d_%s.txt' % (R.RAW, n, rd, O.stamp())
        # O.invoke looks for bittu.so under O.TOP
        j = O.invoke('%s/full_c%d_s1' % (R.TOP, s['cap']), 'bittu_%s_r%d' % (n, rd), ['--mode', 'real', '--stats-only', '--repeat', '1'] + R.hopts('full', s['cap']) + R.round_args(n, r, qf, blocks), tolerate=True, inject=rep)
        if j['bad_ours_vs_cpu'] or j['unfinished']: sys.exit('STOP result differs under BITTU %s %d' % (n, rd))
        rec = parse(rep)
        lanes = [len(v) for v in rec.values()]; mx = [max(v) for v in rec.values()]; tot = [sum(v) for v in rec.values()]; runs = [c for v in rec.values() for c in v if c]
        sessions = sum(lanes); kernel = round(j['mean_sessions'] * j['checked'])
        row = dict(set=n, round=rd, queries=j['checked'], active=len(act), lane_sessions=sessions, kernel_sessions=kernel, warp_sessions=len(rec), sessions_per_query=sessions / j['checked'], lanes_per_session=sessions / len(rec),
                   candidates_per_run=float(np.mean(runs)) if runs else 0.0, run_max=int(max(runs)) if runs else 0, inner_iterations_per_session=sum(mx) / len(rec), inner_fullness=sum(tot) / (32 * sum(mx)) if sum(mx) else 0.0,
                   lanes_with_candidates=sum(sum(c > 0 for c in v) for v in rec.values()) / len(rec), candidates_per_query=sum(tot) / j['checked'])
        out.append(row)
        print('BITTU %-7s round %2d queries %5d | sessions/query %.2f (kernel %.2f) | lanes/session %.1f | with candidates %.1f | run %.2f (max %d) | inner iterations/session %.2f, fullness %.3f | candidates/query %.1f' % (
            n, rd, j['checked'], row['sessions_per_query'], kernel / j['checked'], row['lanes_per_session'], row['lanes_with_candidates'], row['candidates_per_run'], row['run_max'], row['inner_iterations_per_session'], row['inner_fullness'], row['candidates_per_query']), flush=True)
        if sessions != kernel: sys.exit('STOP: BITTU counts differ from the kernel count')
        os.remove(rep)
json.dump(out, open('%s/bittu_%s.json' % (R.RAW, O.stamp()), 'x'), indent=1)

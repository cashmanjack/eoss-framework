"""Follow up, designed after seeing run.py's results (no prediction file): our first launch with and without one prior one block launch of the same kernel, no spin,
interleaved, 5 processes each, same builds and gate markers.   /usr/bin/python3 pre.py run | report"""
import glob, importlib.util, json, os, statistics as st, sys
sp = importlib.util.spec_from_file_location('m', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
A, O = M.A, M.O
CONDS = {'plain': [], 'pre': ['--prelaunch']}
if sys.argv[1] == 'run':
    for rep in range(M.REPS):
        for n in A.SETS:
            for o in A.ORDERS:
                for c, extra in CONDS.items():
                    name, h = M.opts(n); M.warm()
                    j = O.invoke(A.binp(name, 1), 'p_%s_%s_%s_r%d' % (c, n, o, rep), ['--mode', 'real', '--stats-only', '--repeat', '9'] + extra + h + A.args(n, o))
                    M.check(j, (n, o, c))
                    print('P %-8s %-5s %-5s %d first %.4f warm %.4f (%4.0f MHz)' % (n, o, c, rep, j['ttu_ms'][0], st.median(j['ttu_ms'][1:]), j['mhz_before_ttu_first']), flush=True)
print('| input, order | first / warm, as is (MHz) | first / warm after a one block launch (MHz) |\n|---|---|---|')
for n in A.SETS:
    for o in A.ORDERS:
        row = []
        for c in CONDS:
            J = [json.load(open(f)) for r in range(M.REPS) for f in glob.glob('%s/p_%s_%s_%s_r%d_2*.json' % (M.RAW, c, n, o, r))]
            assert len(J) == M.REPS
            f = st.median(j['ttu_ms'][0] for j in J); w = st.median(st.median(j['ttu_ms'][1:]) for j in J)
            row.append('%.3f / %.3f = %.2f (%.0f)' % (f, w, f / w, st.median(j['mhz_before_ttu_first'] for j in J)))
        print('| %s, %s | %s | %s |' % (n, o, row[0], row[1]))

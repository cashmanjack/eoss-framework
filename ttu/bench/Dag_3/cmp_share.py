"""cmp_share.py KIND RUNJSON GASDUMP [CAP FLAG]: observed records of the F712 run per lane vs the session model (Dag_3/climb.py) and the plain walk A. CPU only."""
import json, struct, sys, os, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'Dag_2'))
import climb as CL, model as M, edit as E
import importlib.util
_sp=importlib.util.spec_from_file_location('dag2an', os.path.join(HERE,'..','Dag_2','analyze.py')); AN=importlib.util.module_from_spec(_sp); _sp.loader.exec_module(AN)
PRED = os.path.expanduser('~/eoss/notes/dag2/pred')

def build(kind, d):
    T0 = M.Tree(d)
    sym = open('/dev/shm/dag2/pk_%s.txt.sym' % kind).read().split(); pa, pb = sym[2], sym[4]
    oa, ob = T0.off[pa], T0.off[pb]
    pokes = [(oa + 0x1c, (E.first_child(d, ob) - oa) // 0x80)]
    return T0, M.Tree(d, pokes), pa, pb

def main():
    kind, run, gd = sys.argv[1:4]; cap = int(sys.argv[4]) if len(sys.argv) > 4 else 3; flag = sys.argv[5] if len(sys.argv) > 5 else 'over'
    d = open(gd, 'rb').read(); T0, T, pa, pb = build(kind, d)
    P = json.load(open('%s/pred_%s.json' % (PRED, kind)))['rows']; L, st, fin = AN.lanes(run, gd)
    U0, U = CL.Unit(T0, cap, flag), CL.Unit(T, cap, flag); tally = collections.Counter(); out = []
    for i, p in enumerate(P[:len(L)]):
        o, dr = [-1.0, p['y'], p['z']], [1.0, 0, 0]
        obs = sorted(r for r, c in L[i]['recs'])
        A = sorted(T.walk(o, dr, 'A')[0]); ctl = sorted(T0.walk(o, dr, 'A')[0])
        c0, s0, st0, x0 = U0.run(o, dr); c1, s1, st1, x1 = U.run(o, dr)
        m0 = sorted(r for r, pr in c0); m1 = sorted(r for r, pr in c1)
        out.append((i, p['cat'], len(obs), L[i]['sessions'], len(ctl), len(A), len(m0), len(m1), s1, st1, 'obs=A' if obs == A else '', 'obs=M' if obs == m1 else '', 'M0=ctl' if m0 == ctl else 'M0!=ctl', x1))
        tally[(p['cat'], obs == A, obs == m1)] += 1
    print('lane cat obs ses | ctl A M0 M | Msess status | eq   (cap %d flag %s)' % (cap, flag))
    for r in out: print('%3d %-11s %4d %4d | %4d %4d %4d %4d | %4d %-4s | %s %s %s %s' % r)
    print(dict(tally))
if __name__ == "__main__": main()

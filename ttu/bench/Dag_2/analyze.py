"""Dag_2 analysis (CPU): the records the unit returned per lane (candidate words of every session, F657) against the CPU models of pred_<kind>.json.
    analyze.py RUN.json PRED.json [GAS_DUMP_OF_THE_SAME_PROCESS]   prints per class counts; private output."""
import collections, json, os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M

def lanes(run, gasdump):
    j = json.load(open(run)); gas = int(j['gas'], 16); d = open(gasdump, 'rb').read(); ro = struct.unpack_from('<I', d, 0xa0)[0]
    c = j['cands'][0]; out = []
    for lane in c['lanes']:
        recs, ses, extra = [], 0, []
        for k in range(0, len(lane), j['cand_stride']):
            a = lane[k:k + j['cand_stride']]; ses += 1
            if a[0]:
                r = (((a[4] << 32) | a[3]) * 8 - gas - ro) // 8; recs.append((r, a[2] & 63))
        out.append(dict(recs=recs, sessions=ses))
    return out, j.get('cands_status'), c['finished']

def main():
    run, pred = sys.argv[1], json.load(open(sys.argv[2])); gasdump = sys.argv[3]
    L, st, fin = lanes(run, gasdump); P = pred['rows']
    n = min(len(L), len(P)); tally = collections.Counter(); rows = []
    for i in range(n):
        obs = sorted(r for r, c in L[i]['recs']); p = P[i]
        # model record lists are only stored for rays with at most 400 offered; compare counts otherwise
        def eq(m):
            lst = p[m]['recs']
            return None if lst is None else sorted(lst) == obs
        cls = [m for m in 'ABC' if eq(m)]
        ctl = p['control']['offered']
        rows.append((i, p['cat'], len(obs), L[i]['sessions'], ctl, p['A']['offered'], p['B']['offered'], p['C']['offered'], ''.join(cls) or '-', len(set(obs)) != len(obs)))
        tally[(p['cat'], ''.join(cls) or '-')] += 1
    print('cands_status', st, 'finished lanes', fin, 'of', len(L))
    print('lane cat      returned sessions | control A B C | equal-to dup')
    for r in rows: print('%3d %-11s %4d %4d | %4d %4d %4d %4d | %-4s %s' % r)
    print(dict(tally))
if __name__ == '__main__': main()

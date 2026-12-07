"""F675: interference figure data with the light kernel. interference_light.py OUT.csv RAWDIR...   (RAWDIRs hold conc_<group>_*.json and clk_<group>_*.csv: notes/tethys/conc6/light for c4sweep, c4dram; the c4thr rerun is in /dev/shm/c7raw/light; python3 with numpy)
One row per stream arm: random rays on soup:100000 (our checked TTU kernel, light build, 32 SMs on SMs 0, 2, ..., 62, 20 warps) beside a plain stream on the 32 sibling SMs (sib, 4 blocks per SM) or on SMs 64 to 127 (hi, 2 per SM),
RTX 4090 GPU 1, median over launches and 3 repetitions, ratio = rate beside the stream over the alone launches within 1 percent of the same SM clock (conc3_analyze, F244's way).
old_ratio = the same arm of Conc_4 / Conc_1 with the old kernel (raw files of 2026-11-18, conc4_analyze), where it exists."""
import csv, glob, os, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import conc3_analyze as A3, conc4_analyze as A4  # noqa: E402


OLD_MEM = {('sib', 0): 0.021, ('high', 0): 0.134, ('sib', 150): 0.192, ('high', 150): 0.257, ('sib', 800): 0.726, ('high', 800): 0.792}   # old kernel, mem4 (sib) / mem2 (hi), clock matched: model/results_conc_light.md (F654)


def main(out, *dirs):
    old = {o['name']: o['r'] for o in A4.main(os.path.join(HERE, '..', 'notes', 'conc4'))}
    rows = []
    for group in ('c4sweep', 'c4dram', 'c4thr'):
        raw = next((d for d in dirs if glob.glob(os.path.join(d, 'conc_%s_*.json' % group))), None)
        if raw is None: continue
        res, alone, launches = A3.analyze(raw, group)
        data = A3.rows_of(raw, group)
        al = [x for a in alone['soup100000'] for x in launches(a)]
        for (sc, name), v in sorted(res.items()):
            comp = v['comp'].split(':'); typ, pl, lim = comp[0], comp[1], int(comp[2]); sleep = int(comp[3]) // 1000 if len(comp) > 3 else 0
            fp = int(typ[4:]) if typ.startswith('l2fp') else {'mem': 1024, 'dramfew': 256}.get(typ, 0)
            arm = [r for r in data if r['config'] == name]
            rate = st.median(x for r in arm for x in [r['rays_per_us']]); lines = st.median(x for r in arm for x in r.get('lines_per_s', [])) / 1e9 if arm and arm[0].get('lines_per_s') else float('nan')
            lat = st.median(x for r in arm for x in r.get('lat_cyc', [])) if arm and arm[0].get('lat_cyc') else float('nan')
            rows.append(dict(group=group, placement=pl, stream=typ, footprint_mb=fp, sleep_us=sleep, blocks_per_sm=lim, ratio_matched=round(st.median(v['matched']), 4), ratio_paired=round(st.median(v['paired']), 4), ratio_pooled=round(st.median(v['pooled']), 4),
                             rt_rays_per_us=round(rate, 2), alone_rays_per_us=round(st.median(x[0] for x in al), 1), stream_g_lines_per_s=round(lines, 2), stream_load_latency_cycles=round(lat, 0), reps=len(arm), wrong_or_unstored=v['wrong'], old_ratio=round(old.get(name, OLD_MEM.get((pl, sleep), float('nan')) if typ == 'mem' else float('nan')), 4)))
    rows.sort(key=lambda r: (r['placement'], r['sleep_us'], r['footprint_mb'], r['stream']))
    with open(out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return
    for r in rows: print('%-5s %-9s fp %5d MB sleep %3d us  ratio %.4f (old %.4f)  rt %7.1f  lines %5.2f G/s  lat %6.0f cyc  reps %d wrong %d' % (r['placement'], r['stream'], r['footprint_mb'], r['sleep_us'], r['ratio_matched'], r['old_ratio'], r['rt_rays_per_us'], r['stream_g_lines_per_s'], r['stream_load_latency_cycles'], r['reps'], r['wrong_or_unstored']))


if __name__ == '__main__': main(*sys.argv[1:])

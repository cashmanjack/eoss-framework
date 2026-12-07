"""Redraws the interference figure (fig09 style, light kernel) from model/interference_light.csv: interference_light_plot.py OUTDIR  (matplotlib; no GPU).
(a) random ray rate beside the stream over alone against stream footprint, siblings and other TPCs, unthrottled and 150 us sleep; (b) the same ratio against stream lines in flight (lines/s x load latency)."""
import csv, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = [r for r in csv.DictReader(open(os.path.join(HERE, 'interference_light.csv'))) if r['group'] in ('c4sweep', 'c4dram')]
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
f, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6))
for pl, col, lab in (('sib', '#009E73', 'stream on TPC siblings'), ('high', '#D55E00', 'stream on other TPCs')):
    for thr, ls, mk in ((0, '-', 'o'), (150, '--', 's')):
        s = sorted([r for r in R if r['placement'] == pl and int(r['sleep_us']) == thr and r['stream'] != 'dramfew'], key=lambda r: int(r['footprint_mb']))
        a.plot([int(r['footprint_mb']) for r in s], [float(r['ratio_matched']) for r in s], ls, marker=mk, ms=3, color=col, label='%s%s' % (lab, ', 150 us sleep' if thr else ''))
a.axvline(72, color='#666666', ls=':', lw=0.8); a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('stream footprint (MB)'); a.set_ylabel('random ray rate, with stream over alone'); a.legend(frameon=False, fontsize=5.5); a.set_title('(a) 4090, light kernel (F675)', loc='left')
for pl, mk in (('sib', 'o'), ('high', 's')):
    for kind, col, sel in (('L2 (<= 72 MB)', '#0072B2', lambda r: int(r['footprint_mb']) <= 72), ('DRAM (>= 512 MB)', '#D55E00', lambda r: int(r['footprint_mb']) >= 512)):
        s = [r for r in R if r['placement'] == pl and r['stream'] != 'dramfew' and sel(r)]
        b.scatter([float(r['stream_g_lines_per_s']) * 1e9 * float(r['stream_load_latency_cycles']) / 2.73e9 for r in s], [float(r['ratio_matched']) for r in s], marker=mk, c=col, s=14, label='%s, %s' % (pl, kind))
b.set_xscale('log'); b.set_yscale('log'); b.set_xlabel('stream lines in flight (lines/s x latency)'); b.set_ylabel('ray rate ratio'); b.legend(frameon=False, fontsize=5.5); b.set_title('(b) not one curve', loc='left')
f.tight_layout(pad=0.5)
for ext in ('pdf', 'png'): f.savefig(os.path.join(out, 'fig09_light.' + ext), dpi=300)
print('wrote', out)

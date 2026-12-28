"""Interference: ray rate with a memory stream beside it over alone, c4thr rows of model/interference_light.csv. Usage: fig_interference.py [OUTDIR]"""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from _style import *
R = [r for r in csv.DictReader(open(os.path.join(HERE, '..', 'interference_light.csv'))) if r['group'] == 'c4thr']
f, a = plt.subplots(figsize=(W, 2.3))
for pl, col, mk, lab in (('sib', VE, 'o', 'stream on TPC siblings'), ('high', OI, 's', 'stream on other TPCs')):
    s = sorted([r for r in R if r['placement'] == pl], key=lambda r: float(r['stream_g_lines_per_s']))
    a.plot([float(r['stream_g_lines_per_s']) for r in s], [float(r['ratio_matched']) for r in s], '-', marker=mk, ms=3.5, color=col, label=lab)
a.set_xscale('log'); a.set_yscale('log')
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
a.xaxis.set_major_locator(FixedLocator([1,2,5,10])); a.xaxis.set_major_formatter(FixedFormatter(['1','2','5','10'])); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlim(1,10)
a.yaxis.set_major_locator(FixedLocator([0.01,0.1,1])); a.yaxis.set_major_formatter(FixedFormatter(['0.01','0.1','1'])); a.yaxis.set_minor_formatter(NullFormatter())
a.set_xlabel('stream rate (G lines/s)'); a.set_ylabel('ray rate, with stream / alone')
a.set_ylim(0.01, 1.6)
a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, handlelength=1.5)
f.tight_layout(pad=0.4)
out = sys.argv[1] if len(sys.argv) > 1 else HERE
f.savefig(os.path.join(out, 'fig_interference.pdf'))

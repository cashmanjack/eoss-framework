"""Treelet queues against plain orders. (a) 8M soup, random rays, ms (F448); (b) Rungholt bounce rays relative to natural (F440). Usage: fig_treelet.py [OUTDIR]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from _style import *
lab = ['Natural', 'Morton', 'Oracle', 'Queues']
f, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={'width_ratios': [1, 1]})
x = range(4)
a.bar(x[:3], [11.3, 5.5, 4.2], 0.65, color=BL)
a.bar([3], [2.5], 0.65, color=OI, label='inspector')
a.bar([3], [0.6], 0.65, bottom=[2.5], color=VE, label='enqueue')
a.bar([3], [13.1], 0.65, bottom=[3.1], color=GR, label='drain')
a.set_xticks(list(x)); a.set_xticklabels(lab, rotation=30, ha='right', rotation_mode='anchor')
a.set_ylabel('time (ms)'); a.set_ylim(0, 24)
a.set_title('(a) 8M soup, random rays', loc='left')
a.legend(loc='upper left', frameon=False, handlelength=0.8, handletextpad=0.4, labelspacing=0.3)
b.bar(x, [1.00, 3.08, 2.65, 8.88], 0.65, color=BL)
b.set_xticks(list(x)); b.set_xticklabels(lab, rotation=30, ha='right', rotation_mode='anchor')
b.set_ylabel('time / natural'); b.set_ylim(0, 10.5)
b.set_title('(b) Rungholt bounce', loc='left')
f.tight_layout(pad=0.4, w_pad=0.8)
out = sys.argv[1] if len(sys.argv) > 1 else HERE
f.savefig(os.path.join(out, 'fig_treelet.pdf'))

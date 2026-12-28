"""Rehost: OptiX time over our time (above 1 = ours faster). Usage: fig_rehost.py [OUTDIR]  (no GPU)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _style import *
import numpy as np
names = ['Uniform', 'Porto', 'Gowalla', 'Glove 3D']
optix = np.array([0.301, 0.362, 0.683, 0.237])   # F550, F551, ms
one = np.array([0.323, 0.154, 0.315, 0.167])     # one candidate per lane
four = np.array([0.352, 0.121, 0.287, 0.162])    # four per lane
f, a = plt.subplots(figsize=(W, 2.3))
x = np.arange(4); w = 0.38
a.bar(x - w/2, optix / one, w, color=BL, label='1 candidate per lane')
a.bar(x + w/2, optix / four, w, color=OI, label='4 per lane')
a.axhline(1, color='k', lw=0.6, ls='--')
a.set_xticks(x); a.set_xticklabels(names); a.set_ylabel('OptiX time / our time')
a.set_ylim(0, 3.4)
a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.2, columnspacing=1.0)
f.tight_layout(pad=0.4)
out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
f.savefig(os.path.join(out, 'fig_rehost.pdf'))

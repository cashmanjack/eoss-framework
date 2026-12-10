"""LocOpt_1: one line per ncu csv (/dev/shm/locopt/raw/ncu_TAG_*.csv).   ncu_sum.py TAG"""
import csv, glob, sys
for f in sorted(glob.glob('/dev/shm/locopt/raw/ncu_%s_*.csv' % sys.argv[1]), key=lambda f: f.split('_')[-3] + f.split('_')[-2]):
    L = open(f).read().split('\n'); s = next(i for i, l in enumerate(L) if l.startswith('"ID"')); x = list(csv.DictReader(L[s:]))[1]
    v = lambda k: float(x[k].replace(',', ''))
    print('%-44s ms %6.3f L1hit %5.1f%% L2hit %5.1f%% L2req %5.0f M DRAMrd %6.2f GB SMactive max/avg %.2f' % (' '.join([f.split('_')[-3], f.split('_')[-2]]), v('gpu__time_duration.sum') / 1e6,
          v('l1tex__t_sector_hit_rate.pct'), v('lts__t_sector_hit_rate.pct'), v('lts__t_sectors.sum') / 1e6, v('dram__bytes_read.sum') / 1e9, v('sm__cycles_active.max') / v('sm__cycles_active.avg')))

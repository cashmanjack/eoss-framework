"""ncu_sum.py CSV...: the launch__, smsp__, memory and time columns of every profiled launch (one block per file)."""
import csv, sys
SKIP = ('device__', 'nvlink', 'numa', 'c2clink', 'profiler__')
for f in sys.argv[1:]:
    rows = [r for r in csv.reader(open(f)) if r and not r[0].startswith('==')]
    h = rows[0]; print('==', f.rsplit('/', 1)[-1])
    for r in rows[2:]:
        d = dict(zip(h, r))
        keep = {k: v for k, v in d.items() if '__' in k and not k.startswith(SKIP) and v not in ('', '0') and not k.endswith(('.avg', '.max', '.min')) or k in ('smsp__warps_active.avg.per_cycle_active', 'smsp__cycles_active.avg', 'smsp__thread_inst_executed_per_inst_executed.ratio')}
        keep = {k: v for k, v in keep.items() if k not in ('launch__shared_mem_config_size', 'launch__func_cache_config', 'launch__context_id', 'launch__stream_id', 'launch__function_pcs', 'launch__tpc_enabled', 'smsp__warps_active.sum.per_cycle_active', 'smsp__cycles_active.sum')}
        print(' ' + d.get('Kernel Name', '')[:20], keep)

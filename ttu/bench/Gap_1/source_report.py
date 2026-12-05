"""Warp instructions by opcode group and stall samples by reason, from the two ablate.py source reports (private; they hold our process's code). Prints counts only."""
import collections, glob, json, os, sys
sys.path.insert(0, os.path.expanduser('~/opt/cuda-12.8/nsight-compute-2025.1.1/extras/python'))
import ncu_report


def group(op):
    o = op.upper().split('.')[0]
    if o.startswith('TTU'): return 'traversal unit instructions'
    if o in ('LDL', 'STL'): return 'local memory (stack) load and store'
    if o in ('LDG', 'STG', 'LD', 'ST') or o.startswith('ATOM') or o.startswith('RED') or o.startswith('SULD'): return 'global memory load, store, atomic'
    if o.startswith('LDC') or o.startswith('ULDC'): return 'constant memory load'
    if o in ('BRA', 'BRX', 'JMP', 'JMX', 'CALL', 'RET', 'EXIT', 'BSSY', 'BSYNC', 'BREAK', 'YIELD', 'WARPSYNC', 'SSY', 'SYNC', 'BMOV', 'NOP', 'KILL', 'MEMBAR', 'DEPBAR', 'BAR'): return 'control, synchronisation, NOP'
    return 'arithmetic, moves, predicates, other'


out = {}
for who in ('ours', 'optix'):
    rep = ncu_report.load_report(sorted(glob.glob('/dev/shm/rgap/raw/src_%s_*.ncu-rep' % who))[-1])
    a = rep.range_by_idx(0).action_by_idx(0)                      # first profiled launch
    def inst(name):
        m = a.metric_by_name(name); c = m.correlation_ids()
        return [(c.as_string(i) if name.startswith('sass__') else c.as_uint64(i), m.as_uint64(i)) for i in range(m.num_instances())]
    g = collections.Counter()
    for op, v in inst('sass__inst_executed_per_opcode'): g[group(op)] += v
    stalls = {}
    for n in a.metric_names():
        if n.startswith('smsp__pcsamp_warps_issue_stalled_') and not n.endswith('_not_issued'):
            v = a.metric_by_name(n).as_uint64()
            if v: stalls[n[len('smsp__pcsamp_warps_issue_stalled_'):]] = v
    by_group = collections.Counter()
    for pc, v in inst('smsp__pcsamp_sample_count'):
        s = a.sass_by_pc(pc).split()
        if s and s[0].startswith('@'): s = s[1:]
        by_group[group(s[0]) if s else 'unknown'] += v
    out[who] = dict(warp_inst=a.metric_by_name('inst_executed').as_uint64(), warp_inst_by_group=dict(g), samples=a.metric_by_name('smsp__pcsamp_sample_count').as_uint64(), stall_reasons=stalls, samples_by_waiting_instruction=dict(by_group))
print(json.dumps(out, indent=1))

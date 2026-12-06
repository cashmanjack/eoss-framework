"""Part C: uniform and Porto, one process per 32 query chunk (same process GAS dump), node entries and the F524 rebuild.  partc.py SET FIRST COUNT STEP"""
import subprocess, sys, os, json, glob, collections
name, first, count, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
HERE = os.path.dirname(os.path.abspath(__file__)); tot = collections.Counter()
for k in range(count):
    ci = first + k * step
    p = subprocess.run(['python3', HERE + '/samegas.py', name, str(ci)], capture_output=True, text=True, timeout=300, env=dict(os.environ, TTU_GPU='1'))
    if p.returncode: sys.exit('STOP chunk %d\n%s%s' % (ci, p.stdout[-1500:], p.stderr[-1500:]))
    gas, js = p.stdout.split()[-2], p.stdout.split()[-3]
    q = subprocess.run(['python3', HERE + '/rebuild.py', name, gas, js, '--json'], capture_output=True, text=True)
    os.remove(gas)
    line = [l for l in q.stdout.splitlines() if l.startswith('JSON')]
    if not line: sys.exit('rebuild failed %s' % q.stderr[-1500:])
    for a, b in json.loads(line[0][5:]).items(): tot[a] += b
    print('chunk', ci, 'done', flush=True)
print('TOTAL', name, 'chunks', count, dict(tot))

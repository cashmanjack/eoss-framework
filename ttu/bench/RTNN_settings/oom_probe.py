import sys, os, re, subprocess, time, json
sys.path.insert(0, '/home/min/a/cashman3/eoss-tethys/ttu/bench/RTNN_settings'); sys.path.insert(0, '/home/min/a/cashman3/eoss-tethys/ttu/bench/Base_1')
import run as S, base_common as B
r = S.PREP['porto1m']['r99']['50']; path = S.DATA['porto1m'][0]; T = S.Truth(path); E = B.env(); out = []
for mode in ('knn', 'radius'):
    for extra in (['-ac', '0', '-cr', '1'], ['-ac', '0', '-cr', '0.5']):
        base = ['-f', path, '-sm', mode, '-r', repr(r), '-k', '50', '-m', '0', '-d', '0', '-p', '1', '-s', '2'] + extra
        B.idle_check()
        dump = S.RAW + '/oomdump_%s.f32' % time.strftime('%H%M%S%f')
        exe = S.TOP + '/check50/build/bin/optixNSearch'
        p = subprocess.run(['timeout', '-k', '2', '600', exe] + base + ['-c', '1'], cwd=os.path.dirname(exe), env=dict(E, RTNN_CHECK='1', RTNN_DUMP=dump), capture_output=True, text=True)
        rec = dict(mode=mode, extra=extra, rc=p.returncode)
        if p.returncode == 0:
            rec.update(S.exact(dump, T, 50, r, mode)); os.remove(dump); v = []
            exe = S.TOP + '/clean50/build/bin/optixNSearch'
            for i in range(3):
                x = B.run([exe] + base, os.path.dirname(exe), E, 600); q = S.parse(x['stdout']); v.append(q['total search time'] - q['result copy D2H']); rec['launches'] = len(q['launched'])
            rec['device_ms'] = v
        out.append(rec); print(rec, flush=True)
json.dump(out, open(S.RAW + '/oom_%s.json' % time.strftime('%Y%m%dT%H%M%S'), 'x'))

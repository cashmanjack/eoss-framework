"""Occ_1 F687: OptiX only traversal time, default against fast build GAS. usage: run_ox.py [NPROC]   (/usr/bin/python3; raw to /dev/shm/occ1/oxraw, timestamped tags; stops at the first failure)
GPU 1 must have no compute process (nvidia-smi process list); every process under timeout -k 2 30."""
import json, os, subprocess, sys, time
TOP = '/dev/shm/occ1'; RAW = TOP + '/oxraw'; os.makedirs(RAW, exist_ok=True)
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', LD_LIBRARY_PATH=os.path.expanduser('~/opt/nvoptix-580.178.04') + ':' + os.path.expanduser('~/opt/cuda-12.8/lib64') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
INPUTS = [('soup100k', 'tri', 'soup100k.tris'), ('soup1m', 'tri', 'soup1m.tris'), ('uni262k', 'aabb', 'uni_boxes.f32')]
BUILDS = [('default', 0), ('fast', 8)]
def idle():
    o = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_bus_id', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    if o: sys.exit('GPU not idle: ' + o)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; res = []
for name, mode, fn in INPUTS:
    for rep in range(n):
        for bname, fl in (BUILDS if rep % 2 == 0 else BUILDS[::-1]):
            idle(); tag = '%s_%s_p%d_%s' % (name, bname, rep, time.strftime('%Y%m%dT%H%M%S'))
            p = subprocess.run(['timeout', '-k', '2', '30', TOP + '/oxtime', mode, TOP + '/oxtime_dev.ptx', TOP + '/' + fn, str(fl), RAW, tag, '30'], capture_output=True, text=True, env=ENV)
            if p.returncode: sys.exit('FAILED %s rc %d\n%s%s' % (tag, p.returncode, p.stdout[-800:], p.stderr[-800:]))
            for l in p.stdout.splitlines(): j = json.loads(l); j.update(input=name, build=bname, proc=rep, rawtag=tag); res.append(j)
            time.sleep(1)
out = RAW + '/summary_%s.json' % time.strftime('%Y%m%dT%H%M%S'); json.dump(res, open(out, 'x'), indent=0); print(out)

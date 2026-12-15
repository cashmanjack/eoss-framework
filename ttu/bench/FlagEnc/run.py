"""Flag / mask / tmax encoding study: one memdump process per variant (own OptiX launch, no TTU code of ours).
Each variant: compile PTX with -D constants, memdump read --fn --fnrel -0x10000 --len 0x10000 (kernel method),
raw window to /dev/shm/flagenc (NVIDIA code, private, never git). GPU from gpucfg (set TTU_GPU)."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
OD = os.path.join(HERE, '..', '..', 'optix_dump')
sys.path.insert(0, os.path.join(HERE, '..', '..', 'config'))
import gpucfg
CFG = gpucfg.load(); ENV = CFG.env()
OUT = os.environ.get('FE_OUT', '/dev/shm/flagenc'); os.makedirs(OUT, exist_ok=True)   # pc14: FE_OUT=notes/flagenc_sm120
BUSY_CMD = os.environ.get('FE_GPUCHECK')   # pc14: script that exits 0 only when the GPU is free (the Steam helper counts as a compute process there)
OPTIX = os.environ.get('OPTIX_ROOT', os.path.expanduser('~/optix_sdk'))
F = dict(NONE=0, DISABLE_ANYHIT=1, ENFORCE_ANYHIT=2, TERMINATE=4, DISABLE_CLOSESTHIT=8, CULL_BACK=16, CULL_FRONT=32,
         CULL_OPAQUE=64, CULL_NON_OPAQUE=128)
VARS = {'base': {}}
for k, v in F.items():
    if v: VARS['f_' + k] = dict(FLAGS=v)
VARS['f_TERM_DISCH'] = dict(FLAGS=12)
for m in (15, 1, 128, 0): VARS['m_%d' % m] = dict(MASK=m)
VARS['t_0p05'] = dict(TMAX='0.05f'); VARS['t_2'] = dict(TMAX='2.0f'); VARS['tmin_0p1'] = dict(TMIN='0.1f')
WIN = os.environ.get('FE_WIN', '0x10000')   # window length (max 0x10000)
OFF = os.environ.get('FE_OFF', '0x10000')   # window start below the kernel (0x12000 reaches the callee below the default window)
sel = sys.argv[1:] or list(VARS)
stamp = time.strftime('%Y%m%dT%H%M%S')
for name in sel:
    d = VARS[name]
    ptx = os.path.join(OUT, name + '.ptx')
    defs = ['-D%s=%s' % kv for kv in d.items()]
    r = subprocess.run(['nvcc', '-O2', '-arch=' + CFG.sm.replace('sm', 'sm_'), '-ptx', '-I' + OPTIX + '/include', '-I' + OD,
                        '-o', ptx, os.path.join(HERE, 'memdump_var_dev.cu')] + defs, capture_output=True, text=True)
    if r.returncode: sys.exit(r.stderr)
    # memdump loads memdump_dev.ptx from its own directory: copy the exe next to the variant ptx
    exe = os.path.join(OUT, 'md_' + name); os.makedirs(exe, exist_ok=True)
    # FE_MDEXE: a memdump built elsewhere (RTX 2060: /dev/shm/t75/md/memdump)
    subprocess.run(['cp', os.environ.get('FE_MDEXE', os.path.join(OD, 'memdump')), exe + '/memdump']); subprocess.run(['cp', ptx, exe + '/memdump_dev.ptx'])
    raw = os.path.join(OUT, '%s_%s.bin' % (name, stamp))
    if os.path.exists(raw): sys.exit('exists ' + raw)
    if BUSY_CMD:
        if subprocess.run([BUSY_CMD], capture_output=True).returncode: sys.exit('GPU busy (check script)')
    else:
        r = subprocess.run(['nvidia-smi', '-i', str(CFG.index), '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
        if r.stdout.strip(): sys.exit('GPU busy')
    cmd = ['timeout', '-k', '2', '30', exe + '/memdump', 'read', '--fn', '--fnrel', '-' + OFF, '--method', 'kernel', '--len', WIN, '--out', raw] + (['--cufoff', os.environ['FE_CUFOFF']] if os.environ.get('FE_CUFOFF') else [])   # driver 595: FE_CUFOFF=0x88
    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
    print(name, 'exit', r.returncode, r.stdout.strip().splitlines()[-1:] , r.stderr.strip()[-200:])
    if r.returncode: sys.exit('stopping at first failure')

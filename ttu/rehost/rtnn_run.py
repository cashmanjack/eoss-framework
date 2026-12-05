"""One run of a rehosted RTNN kernel (R3 to R5): the same preconditions as ttu/harness/setup3/run.py.

    rtnn_run.py BUILD OUTDIR LABEL [host options]       e.g.  rtnn_run.py /dev/shm/t9r/k_s1 notes/rehost r3_w1 --mode real --pts 4096 --r 0.08 --warps 1

Refuses unless: BUILD.checked holds this file's sha256 (check_seq passed on this exact file); `who` and nvidia-smi are logged and no process of anyone is on any GPU;
gpucfg accepts the driver. Runs `timeout -k 2 30` on the GPU gpucfg selects (TTU_GPU=1 here). The raw json is OUTDIR/LABEL_<timestamp>.json, created with mode x.
Stage 0 builds run with --mode inject (fake candidates, the group is NOPs); stage 1 builds with --mode real."""
import hashlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'config'))
import gpucfg
import stagegate


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def main():
    build, outdir, label = sys.argv[1:4]; extra = sys.argv[4:]
    sha = hashlib.sha256(open(build, 'rb').read()).hexdigest()
    chk = build + '.checked'
    if not os.path.exists(chk) or open(chk).read().strip() != sha:
        sys.exit('refused: check_seq.py has not passed on this binary (%s)' % sha)
    stagegate.require(build)   # stage 1 needs the stage 0 pass marker of this exact file
    meta = json.load(open(build + '.layout.json'))
    print('who:\n' + sh(['who']))
    apps = sh(['nvidia-smi', '--query-compute-apps=pid,name,gpu_uuid', '--format=csv,noheader'])
    print('nvidia-smi compute apps (all GPUs): %s' % (apps or 'none'))
    if apps: sys.exit('refused: a GPU process exists (%s)' % apps)
    os.environ['TTU_GPU'] = os.environ.get('TTU_GPU', '1')
    cfg = gpucfg.load(); cfg.check_idle()
    env = cfg.env(dict(os.environ))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, '%s_%s.json' % (label, time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (int(time.time() * 1e6) % 1000000)))
    open(out, 'x').close()
    d = os.path.dirname(os.path.abspath(build))
    gasf = os.path.join(outdir, 'gas_%s_%s.bin' % (label, time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (int(time.time() * 1e6) % 1000000)))
    if not os.environ.get('RTNN_NO_GAS'):   # the GAS of every scene we run is saved (private); RTNN_NO_GAS skips it (home quota; the scenes are regenerated from the recorded seed)
        open(gasf, 'x').close(); extra = extra + ['--dump-gas', gasf]
    if '--inject' in extra:   # an NVBit tool (BITTU), as in setup3/run.py; BITTU_* settings come from the caller's environment
        i = extra.index('--inject'); env['CUDA_INJECTION64_PATH'] = os.path.abspath(extra[i + 1]); del extra[i:i + 2]
    ptxname = 'rtnn_dev.ptx'
    if '--ptx' in extra:   # another OptiX reference module next to the build (rtnn_dev.cu with -DNOCOUNT, -DPAYCOUNT)
        i = extra.index('--ptx'); ptxname = os.path.basename(extra[i + 1]); del extra[i:i + 2]
    ncu = []
    if '--ncu' in extra:   # Nsight Compute around the checked binary, as ttu/harness/setup3/run.py (same timeout, caches and clocks left alone): --ncu METRICS --ncu-out CSV [--ncu-kernel NAME]
        i = extra.index('--ncu'); metrics = extra[i + 1]; del extra[i:i + 2]
        i = extra.index('--ncu-out'); csvf = extra[i + 1]; del extra[i:i + 2]
        kern = 'ttu_one'
        if '--ncu-kernel' in extra:
            i = extra.index('--ncu-kernel'); kern = extra[i + 1]; del extra[i:i + 2]
        ncu = [os.path.expanduser('~/opt/cuda-12.8/bin/ncu'), '--target-processes', 'all', '-k', kern, '--cache-control', 'none', '--clock-control', 'none', '--metrics', metrics, '--csv', '--page', 'raw', '--log-file', csvf]
    if '--ncu-rep' in extra:   # same, but per instruction counters into a report file (private: it holds the code of our own process): --ncu-rep FILE [--ncu-kernel NAME]
        i = extra.index('--ncu-rep'); repf = extra[i + 1]; del extra[i:i + 2]
        kern = 'ttu_one'
        if '--ncu-kernel' in extra:
            i = extra.index('--ncu-kernel'); kern = extra[i + 1]; del extra[i:i + 2]
        if os.path.exists(repf): sys.exit('refused: %s exists' % repf)
        ncu = [os.path.expanduser('~/opt/cuda-12.8/bin/ncu'), '--target-processes', 'all', '-k', kern, '--cache-control', 'none', '--clock-control', 'none', '--section', 'SourceCounters', '-o', repf]
    cmd = ['timeout', '-k', '2', '30'] + ncu + [build, os.path.join(d, ptxname), os.path.join(d, 'words.txt'), out] + extra
    print('sha256', sha, '| stage', meta['stage'], '| rounds', meta['rounds'], '| inline', meta['inline'], '|', ' '.join(extra))
    r = subprocess.run(cmd, env=env)
    print('exit', r.returncode, '| raw file', out)
    print('GPU %d after:' % cfg.index, sh(['nvidia-smi', '-i', str(cfg.index), '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader']), '| procs:', sh(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']) or 'none')
    sys.exit(r.returncode)


if __name__ == '__main__':
    main()

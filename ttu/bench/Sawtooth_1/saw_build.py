"""Sawtooth_1 build: the shared harness files are not edited. Two generated copies in /dev/shm/saw/src, each from asserted single text insertions:
  host: ttu/harness/setup3/setup3.cu + #include saw_ext.h, a hook after the constants block is built (SAW_ARMS set), and the soup seed from SAW_SEED.
  patcher: ttu/harness/setup3/build_patch.py + per ray start word (SAW_STARTRAY=1): after each ray load, MOV R70 <- the tmin slot, tmin <- 0 (both copies). Unset = identical output.
    saw_build.py host | kernel BASE|START          (BASE = the plain light kernel from the same patcher copy)
Kernel: the F722 light kernel (--slim --loop 32 --coal --hoist --lean-ld --ray32) with --outer 1: one ray per lane, any grid size. check_seq must pass."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3'); TOP = '/dev/shm/saw'; SRC = TOP + '/src'; B = TOP + '/b'
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); CUDA = os.path.expanduser('~/opt/cuda-12.8')
ENV = dict(os.environ, CUDA_HOME=CUDA, PATH=CUDA + '/bin:' + os.environ['PATH'])


def insert(text, anchor, new, before=False):
    assert text.count(anchor) == 1, (anchor, text.count(anchor))
    return text.replace(anchor, new + anchor if before else anchor + new)


def host():
    os.makedirs(SRC, exist_ok=True); os.makedirs(B, exist_ok=True)
    s = open(S3 + '/setup3.cu').read()
    s = insert(s, '#include <cuda_runtime.h>\n', '#include <cub/device/device_radix_sort.cuh>\n')   # before setup3's #define N 96
    s = insert(s, '\nint main(', '\n#include "saw_ext.h"\n', before=True)
    s = insert(s, '    const std::vector<unsigned> &up = ray32 ? cin : in;\n',
               '    if (getenv("SAW_ARMS")) { if (!ray32) { fprintf(stderr, "saw: needs --ray32\\n"); return 2; } SawCtx sc{cin.data(), (unsigned long long)gas, root, (size_t)bs.outputSizeInBytes, pipe, &sbt, prm, dprm}; const int rc = saw_main(sc); fprintf(jf, "\\n}\\n"); fclose(jf); return rc; }\n')
    a = 'std::mt19937 g(1234); std::uniform_real_distribution<float> U(-1.f, 1.f);\n        std::vector<Tri> v; v.reserve(n);'
    s = insert(s, a, '', before=True).replace(a, a.replace('g(1234)', 'g(getenv("SAW_SEED") ? (unsigned)atoi(getenv("SAW_SEED")) : 1234u)'))
    open(SRC + '/saw_host.cu', 'w').write(s)
    inc = ['-I' + os.path.expanduser('~/optix_sdk/include'), '-I' + S3, '-I' + HERE]
    subprocess.run([CUDA + '/bin/nvcc', '-O2', '-arch=sm_89'] + inc + ['-o', B + '/saw_host', SRC + '/saw_host.cu', '-lcuda', '-lnvidia-ml'], check=True, env=ENV)
    subprocess.run([CUDA + '/bin/nvcc', '-O2', '-arch=sm_89', '-ptx'] + inc + ['-o', B + '/setup3_dev.ptx', S3 + '/setup3_dev.cu'], check=True, env=ENV)
    sys.path.insert(0, S3); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Trav_sem'))
    from run import words_of  # noqa: E402
    if not os.path.exists(B + '/words.txt'): open(B + '/words.txt', 'w').write(' '.join(words_of('none')) + '\n')


def patcher():
    s = open(S3 + '/build_patch.py').read()
    a = '    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))   # all loads done\n    if smfilter:'
    # the extra instructions go BEFORE the "all loads done" NOP (check_seq B12 wants that NOP last, before ISETP P0), behind their own wait on all scoreboards
    new = ("    if os.environ.get('SAW_STARTRAY'):\n"
           "        assert ray32 and hoist and coal and slim and loop and outer and 70 in HCOPY and RAYSLOT[13] == 9 and RAYSLOT[53] == 9\n"
           '        body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))\n'
           '        body.append(mov_reg(phys(70), phys(13), 1))\n'
           '        body.append(mov_reg(phys(13), 255, 1))\n'
           '        body.append(mov_reg(phys(53), 255, 1))\n' + a)
    assert s.count(a) == 1
    out = SRC + '/saw_build_patch.py'
    open(out, 'w').write('import sys, os\n__file__ = %r\n' % (S3 + '/build_patch.py') + s.replace(a, new))
    return out


def kpath(kind, stage): return '%s/%s_s%d' % (B, kind, stage)


def kernel(kind):
    assert kind in ('base', 'start')
    p = patcher(); env = dict(ENV); env.pop('SAW_STARTRAY', None)
    if kind == 'start': env['SAW_STARTRAY'] = '1'
    for stage in (0, 1):
        out = kpath(kind, stage)
        cmd = [VENV, p, '--stage', str(stage), '--bin', B + '/saw_host', '--slim', '--remap', '--compact-out', '--regs', '96', '--max-out', '61', '--loop', '32', '--outer', '1', '--stride', '8',
               '--coal', '--hoist', '--lean-ld', '--ray32', '--out', out]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode: sys.exit(r.stdout + r.stderr)
        c = subprocess.run([VENV, os.path.join(S3, 'check_seq.py'), out], env=env, capture_output=True, text=True)
        if 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('built', out, 'check_seq ALL PASS', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'host': host()
    else: kernel(sys.argv[2])

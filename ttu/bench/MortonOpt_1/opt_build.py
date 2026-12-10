"""MortonOpt_1 build: indirect ray indexing for the light triangle kernel. Shared harness files are not edited: two generated copies in /dev/shm/mopt/src, each from asserted single text replacements.
  host: ttu/harness/setup3/setup3.cu + #include opt_ext.h, a hook after the constants block is built (MOPT_ARMS set), the soup seed from MOPT_SEED.
  patcher: ttu/harness/setup3/build_patch.py with MOPT_IND set (unset = the plain light kernel, "base"):
     din = [512 B constants][ray_idx[CAP], 4 B each][rays, 32 B each, the application's own {o, tmin, d, tmax} layout]
     each lane: idx = ray_idx[lane]; ray = rays[idx] (the four 8 byte loads at offsets 8, 16, 24, 0 of the record);
     MOPT_IND=ind: the 16 byte hit record goes to hits[idx];  =seq: to hits[lane], with idx in the fourth word (instead of rounds left).
    opt_build.py host | kernel base|ind|seq
Kernel flags: the F722 light kernel (--slim --loop 32 --coal --hoist --lean-ld --ray32 --outer 1). check_seq must pass."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3'); TOP = '/dev/shm/mopt'; SRC = TOP + '/src'; B = TOP + '/b'
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); CUDA = os.path.expanduser('~/opt/cuda-12.8')
ENV = dict(os.environ, CUDA_HOME=CUDA, PATH=CUDA + '/bin:' + os.environ['PATH'])
CAP = 1 << 23                              # ray_idx entries
RAYBASE = (512 + 4 * CAP) // 32            # the ray array starts this many 32 byte records into din
RIDX, F32 = 92, 93                         # free physical registers (--regs 96)


def sub(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def host():
    os.makedirs(SRC, exist_ok=True); os.makedirs(B, exist_ok=True)
    s = open(S3 + '/setup3.cu').read()
    s = sub(s, '#include <cuda_runtime.h>\n', '#include <cuda_runtime.h>\n#include <cub/device/device_radix_sort.cuh>\n')
    s = sub(s, '\nint main(', '\n#include "opt_ext.h"\n\nint main(')
    a = '    const std::vector<unsigned> &up = ray32 ? cin : in;\n'
    s = sub(s, a, a + '    if (getenv("MOPT_ARMS")) { if (!ray32) { fprintf(stderr, "mopt: needs --ray32\\n"); return 2; } OptCtx oc{cin.data(), pipe, &sbt, prm}; const int rc = opt_main(oc); fprintf(jf, "\\n}\\n"); fclose(jf); return rc; }\n')
    a = 'std::mt19937 g(1234); std::uniform_real_distribution<float> U(-1.f, 1.f);\n        std::vector<Tri> v; v.reserve(n);'
    s = sub(s, a, a.replace('g(1234)', 'g(getenv("MOPT_SEED") ? (unsigned)atoi(getenv("MOPT_SEED")) : 1234u)'))
    open(SRC + '/opt_host.cu', 'w').write(s)
    inc = ['-I' + os.path.expanduser('~/optix_sdk/include'), '-I' + S3, '-I' + HERE, '-DMOPT_CAP=%d' % CAP]
    subprocess.run([CUDA + '/bin/nvcc', '-O2', '-arch=sm_89'] + inc + ['-o', B + '/opt_host', SRC + '/opt_host.cu', '-lcuda', '-lnvidia-ml'], check=True, env=ENV)
    subprocess.run([CUDA + '/bin/nvcc', '-O2', '-arch=sm_89', '-ptx'] + inc + ['-o', B + '/setup3_dev.ptx', S3 + '/setup3_dev.cu'], check=True, env=ENV)
    sys.path.insert(0, S3); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Trav_sem'))
    from run import words_of  # noqa: E402
    if not os.path.exists(B + '/words.txt'): open(B + '/words.txt', 'w').write(' '.join(words_of('none')) + '\n')


def patcher():
    s = open(S3 + '/build_patch.py').read()
    # 1. before the constants are hoisted: idx = ray_idx[lane], R1 (record index of the ray load) = idx + RAYBASE, R93 = 32
    a = "        if coal: body.append(iadd3_imm(CO['R16'], 255, 16, 6))       # byte factor of the 16 byte records\n"
    s = sub(s, a, a + (
        "        if IND:\n"
        "            body.append(ctrl.write_control(field(field(field(wide[0], 16, in_ptr), 24, CO['OG']), 64, OW), stall=15))   # in + 4 x lane\n"
        "            body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))   # the 64 bit address must be ready for the load (8 cycles was not: stage 0 fault)\n"
        "            body.append(ldg_ca(RIDX, in_ptr, 512))\n"
        "            body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))   # a wait placed right after a stall 1 load can pass before its scoreboard is set\n"
        "            body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))\n"
        "            body.append(iadd3_imm(OWI, RIDX, RAYBASE, 6))\n"
        "            body.append(iadd3_imm(F32, 255, 32, 6))\n"))
    # 2. ray address = in + R1 x 32 instead of in + R1 x 4
    s = sub(s, "        body.append(ctrl.write_control(field(field(field(wide[0], 16, in_ptr), 24, OWI), 64, OW), stall=6))\n",
            "        body.append(ctrl.write_control(field(field(field(wide[0], 16, in_ptr), 24, OWI), 64, F32 if IND else OW), stall=8 if IND else 6))\n")
    # 3. hit record address: out + 16 x idx (ind), out + 16 x lane (seq, base)
    s = sub(s, "field(field(field(wide[1], 16, CO['O2']), 24, CO['OG']), 64, CO['R16'])", "field(field(field(wide[1], 16, CO['O2']), 24, RIDX if IND == 'ind' else CO['OG']), 64, CO['R16'])")
    s = sub(s, "enumerate((phys(3), phys(44), phys(45), LCNT))", "enumerate((phys(3), phys(44), phys(45), RIDX if IND == 'seq' else LCNT))")
    # 4. the ray array keeps the application's layout {ox oy oz tmin}{dx dy dz tmax}: the kernel's pairs (oz,tmin)(dx,dy)(dz,tmax)(ox,oy) are at bytes 8, 16, 24, 0
    assert s.count('4 * (RAYSLOT[r] - 8)') == 2
    s = s.replace('4 * (RAYSLOT[r] - 8)', '((4 * (RAYSLOT[r] - 8) + 8) % 32 if IND else 4 * (RAYSLOT[r] - 8))')
    # 5. OxGap_1, MOPT_CC=1: the lane invariant setup words (loaded once per warp) become L1 allocating loads
    s = sub(s, "            for r in HCOPY: body.append(field(field(ldg[r], 16, COPY[r]), 24, CP))\n            for r in HKEEP: body.append(field(field(ldg[r], 16, phys(r)), 24, CP))\n",
            "            for r in HCOPY: body.append(ldg_ca(COPY[r], CP, 4 * r) if CC else field(field(ldg[r], 16, COPY[r]), 24, CP))\n"
            "            for r in HKEEP: body.append(ldg_ca(phys(r), CP, 4 * r) if CC else field(field(ldg[r], 16, phys(r)), 24, CP))\n"
            "            if CC: body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))   # F691: never wait right after a stall 1 load\n")
    # 6. L1Fix_1 (2026-12-09): strips. MOPT_STRIP=S > 1: each lane traces S rays in S rounds of the outer loop (--outer S --stride 256). Initial position = gid + (gid & ~31) x (S - 1), so round r of warp w
    #    traces positions 32 (w S + r) ..: the 32 sorted rays one warp of the S = 1 kernel traces. All S indices are loaded once, before the loop (position + 32 r), and shifted down each round.
    s = sub(s, "        if IND:\n            body.append(ctrl.write_control(field(field(field(wide[0], 16, in_ptr), 24, CO['OG']), 64, OW), stall=15))   # in + 4 x lane\n",
            "        if IND:\n"
            "            if STRIP > 1:\n"
            "                imad = [b for b in orig if low12(b) == 0x824 and ((W(b) >> 16) & 0xff) == 4 and (W(b) >> 32) & 0xffffffff == 0x60]\n"
            "                assert len(imad) == 1\n"
            "                body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))\n"
            "                body.append(lop3_abs_imm(7, F32, CO['OG'], 0xffffffe0, 15))\n"
            "                body.append(ctrl.write_control(field(field(field(field(imad[0], 16, CO['OG']), 24, F32), 32, STRIP - 1, 32), 64, CO['OG']), stall=15))\n"
            "                body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))\n"
            "            body.append(ctrl.write_control(field(field(field(wide[0], 16, in_ptr), 24, CO['OG']), 64, OW), stall=15))   # in + 4 x lane\n")
    s = sub(s, "            body.append(ldg_ca(RIDX, in_ptr, 512))\n", "            for k in range(STRIP): body.append(ldg_ca(IDXR[k], in_ptr, 512 + 128 * k))\n")
    s = sub(s, "        body.append(iadd3_imm(OWI, OWI, stride, 6))\n",
            "        if STRIP > 1:\n"
            "            for k in range(STRIP - 1): body.append(mov_reg(IDXR[k], IDXR[k + 1], 2))\n"
            "            body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))\n"
            "            body.append(iadd3_imm(OWI, RIDX, RAYBASE, 6))\n"
            "        else:\n"
            "            body.append(iadd3_imm(OWI, OWI, stride, 6))\n")
    # 7. MOPT_PF=1: behind ray r's loads, before their wait and so before the group, CCTL.E.PF1 (nvcc 12.8's prefetch.global.L1: opcode 0x98f, 64 bit address, bit 72) of ray r + 1's 32 byte record; it writes no register and is never waited on
    s = sub(s, "    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))   # all loads done\n    if smfilter:",
            "    if PF:\n"
            "        assert STRIP > 1\n"
            "        body.append(ctrl.write_control(iadd3_imm(PFW, IDXR[1], RAYBASE, 15), stall=15))\n"
            "        body.append(ctrl.write_control(field(field(field(wide[0], 16, PFA), 24, PFW), 64, F32), stall=15))\n"
            "        body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))\n"
            "        body.append(_instr(0x798f | (PFA << 24), 0x100, 2, 1, 7, 7, 0))\n"
            "    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))   # all loads done\n    if smfilter:")
    head = ('import sys, os\n__file__ = %r\nIND = os.environ.get("MOPT_IND") or ""\nCC = os.environ.get("MOPT_CC") == "1"\nassert IND in ("", "ind", "seq")\nRAYBASE, RIDX, F32 = %d, %d, %d\n'
            'STRIP = int(os.environ.get("MOPT_STRIP") or 1)\nPF = os.environ.get("MOPT_PF") == "1"\nassert STRIP in (1, 2, 4) and (STRIP == 1 or IND == "seq")\n'
            'IDXR, PFW, PFA = [RIDX, 94, 95, 96][:STRIP], 100, 98\n' % (S3 + '/build_patch.py', RAYBASE, RIDX, F32))
    out = SRC + '/opt_build_patch.py'
    open(out, 'w').write(head + s)
    return out


# kind: (MOPT_IND, L1 allocating setup loads (F732), rays per lane, prefetch). The st* kinds are seqc with strips.
SPEC = {'base': ('', 0, 1, 0), 'basec': ('', 1, 1, 0), 'ind': ('ind', 0, 1, 0), 'indc': ('ind', 1, 1, 0), 'seq': ('seq', 0, 1, 0), 'seqc': ('seq', 1, 1, 0),
        'st2': ('seq', 1, 2, 0), 'st2p': ('seq', 1, 2, 1), 'st4': ('seq', 1, 4, 0), 'st4p': ('seq', 1, 4, 1)}


def kpath(kind, stage): return '%s/%s_s%d' % (B, kind, stage)


def kernel(kind):
    ind, cc, strip, pf = SPEC[kind]
    p = patcher(); env = dict(ENV)
    for k in ('MOPT_IND', 'MOPT_CC', 'MOPT_STRIP', 'MOPT_PF'): env.pop(k, None)
    env.update(MOPT_STRIP=str(strip), MOPT_PF=str(pf), MOPT_CC=str(cc))
    if ind: env['MOPT_IND'] = ind
    for stage in (0, 1):
        out = kpath(kind, stage)
        cmd = [VENV, p, '--stage', str(stage), '--bin', B + '/opt_host', '--slim', '--remap', '--compact-out', '--regs', '104' if strip > 1 else '96', '--max-out', '61', '--loop', '32', '--outer', str(strip), '--stride', '256' if strip > 1 else '8',
               '--coal', '--hoist', '--lean-ld', '--ray32', '--out', out]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode: sys.exit(r.stdout + r.stderr)
        if ind:   # the two registers used by the indirection must not be the home of any kernel word
            meta = json.load(open(out + '.layout.json'))
            used = {meta['regmap'].get(str(x), x) for x in meta['inputs']} | set(meta['regmap'].values())
            assert not ({RIDX, F32} | ({94, 95, 96, 98, 99, 100} if strip > 1 else set())) & used, sorted(used)
        c = subprocess.run([VENV, os.path.join(S3, 'check_seq.py'), out], env=env, capture_output=True, text=True)
        if 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, '\n'.join(x for x in c.stdout.splitlines() if 'FAIL' in x)))
        print('built', out, 'check_seq ALL PASS', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'host': host()
    else: kernel(sys.argv[2])

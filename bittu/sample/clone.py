"""BITTU sampled warp timing: clone a checked kernel so that ONE warp of each block runs a copy with clock probes.

    clone.py --base BIN --out OUT [--warp W]        BIN: a check_seq passed build WITHOUT clock reads (setup3 --remap, or a build_rtnn.py --timing build)

Layout of ttu_one in OUT (kernel slots are fixed, so everything must fit in the template):
    nvcc prologue | dispatch | A: the base body, byte for byte | B: a clone of the base body with probes | NOP padding
Dispatch: Rd = SR_TID.X & ~31 (xor 32 W), P2 = (Rd != 0), @!P2 BRA B. So warp W of the block branches to B (the test is uniform over a warp);
every other warp does not take the branch and runs the base's own code. Both copies are self contained (relative branches only), so A needs no change;
in B the branch offsets are recomputed across the inserted probes. No TTU instruction is added, moved or changed: B's group is the base's group.
Probes (CS2R SR_CLOCKLO into registers the base never uses, written to the lane's out record once, before B's EXIT):
  single group (setup3): before TTUOPEN and right after the wait NOP, the positions of the harness's own --clock build; slots 84..87.
  loop (rehosted RTNN timing build): the positions of the kernel's own clock reads (before the loop, after each session's wait, before the back branch);
  32 bit sums of the start and end clocks in registers, slots 8 and 9 (session cycles of the lane = slot 9 - slot 8, as in the full build).
The output holds NVIDIA code where the base does: keep it in /dev/shm and delete it after the runs."""
import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'harness', 'setup3'))
import build_patch as BP
from ttu.rehost import asm as A
from eoss.binary.patcher import BinaryPatcher
from eoss.binary import elf
from eoss.enc import control as ctrl

W, low12, field = BP.W, BP.low12, BP.field
# registers the probes and the dispatch use (check_seq verifies the base never names them or their neighbours)
SCRATCH = {'single': {'disp': [50, 51], 'probe': [46, 47, 48, 49]},                     # R46:R47 start, R48:R49 end (the --remap clock registers, unused without --clock)
           'loop': {'disp': [122, 123], 'probe': [110, 111, 112, 113, 114, 115]}}       # R110, R111 sums, R112:R113 start, R114:R115 end (the full RTNN build's own, unused with --timing)
SLOTS = {'single': [84, 85, 86, 87], 'loop': [8, 9]}
BRA, BSSY, BSYNC = 0x947, 0x945, 0x941
OTHER_FLOW = (0x949, 0x943, 0x944, 0x942, 0x95a, 0x950)   # BRX, CALL forms, SSY like forms: not supported


def dispatch(warp, regs, b_offset_bytes):
    rd, rt = regs
    d = [ctrl.write_control(BP.s2r_sr(rd, 0x21), stall=8), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
         BP.lop3_abs_imm(7, rd, rd, 0xffffffe0, 6)]
    if warp:
        d += [BP.iadd3_imm(rt, 255, 32 * warp, 6), BP.lop3(rd, rd, rt, 255, 0x3c, 6)]
    d.append(BP.lop3(0, rd, 255, 255, 0xfc, 13, pu=2))                      # P2 = not the sampled warp
    bra = BP.bra_fwd(2, 7, b_offset_bytes)
    d.append(BP.B(W(bra) | (1 << 15)))                                      # @!P2 BRA B
    return d


def body_range(body):
    """(index of the first body instruction after the nvcc prologue, index of the final unpredicated EXIT)."""
    d = next(i for i, b in enumerate(body) if low12(b) in (0x625, 0x825))
    ex = next(i for i, b in enumerate(body) if low12(b) == 0x94d and ((W(b) >> 12) & 0xf) == 7)
    return d, ex


def branch_offset(b):
    o = (W(b) >> 32) & 0xffffffff
    return o - (1 << 32 if o >> 31 else 0)


def set_branch_offset(b, off):
    v = W(b) & ~(0xffffffff << 32) | ((off & 0xffffffff) << 32)
    if low12(b) == BRA:
        v = v & ~(0x3ffff << 64) | ((0x3ffff if off < 0 else 0) << 64)
    return BP.B(v)


def store(template, reg, slot):
    return field(field(template, 32, reg), 40, 4 * slot, 24)


def probes(kind, meta, template):
    """{base instruction index: [instructions inserted before it]}; the key 'exit' means before the final EXIT."""
    g = meta['group_index']
    p = SCRATCH[kind]['probe']; ins = {}
    if kind == 'single':
        assert meta.get('group_len', 19) == 19 and len(meta['groups']) == 1
        ins[g] = [BP.cs2r_clock(p[0])]
        ins[g + 19 + 1] = [BP.cs2r_clock(p[2])]
        ins['exit'] = [store(template, r, s) for r, s in zip(p, SLOTS[kind])]
    else:
        top, back = meta['loop_top'], meta['loop_bra']
        s0, s1, t0, t1 = p[0], p[1], p[2], p[4]
        ins[top - 2] = [A.iadd3_imm(s0, A.RZ, 0), A.iadd3_imm(s1, A.RZ, 0), ctrl.write_control(BP.cs2r_clock(t0), stall=8)]   # before the wait NOP of the input loads
        ins[g + 19 + 1] = [ctrl.write_control(BP.cs2r_clock(t1), stall=8), A.iadd3(s0, s0, t0, stall=2), A.iadd3(s1, s1, t1, stall=2)]
        ins[back] = [ctrl.write_control(BP.cs2r_clock(t0), stall=8)]
        ins['exit'] = [store(template, s0, SLOTS[kind][0]), store(template, s1, SLOTS[kind][1])]
    return ins


def clone(body, d, ex, ins):
    """The clone of body[d:ex + 2] with ins inserted; returns (instructions, indices of the inserted ones)."""
    out, where, inserted = [], {}, []
    for i in range(d, ex + 2):
        where[i] = len(out)                              # a branch to i lands on the first probe inserted before i
        extra = ins.get(i, []) + (ins.get('exit', []) if i == ex else [])
        for x in extra:
            inserted.append(len(out)); out.append(x)
        out.append(body[i])
    for i in range(d, ex + 2):
        k = where[i] + len(ins.get(i, [])) + (len(ins.get('exit', [])) if i == ex else 0)
        b = out[k]
        assert low12(b) not in OTHER_FLOW, 'unsupported control flow at %d' % i
        if low12(b) in (BRA, BSSY):
            t = i + 1 + branch_offset(b) // 16
            if i == ex + 1:                              # BRA self after EXIT
                assert t == i
                continue
            assert d <= t <= ex, 'branch %d leaves the cloned range' % i
            out[k] = set_branch_offset(b, (where[t] - (k + 1)) * 16)
    return out, inserted


def build(basep, out, warp=0):
    meta = json.load(open(basep + '.layout.json'))
    chk = basep + '.checked'
    sha0 = hashlib.sha256(open(basep, 'rb').read()).hexdigest()
    assert os.path.exists(chk) and open(chk).read().strip() == sha0, 'the base has not passed check_seq'
    assert not meta.get('clock') and meta.get('sm', 89) == 89 and 0 <= warp < 32
    kind = 'loop' if meta.get('rtnn') else 'single'
    if kind == 'loop':
        assert meta.get('timing'), 'rehosted base: a --timing build (no clock reads)'
    else:
        assert meta.get('remap') and not any(meta.get(k) for k in ('twice', 'loop', 'slim', 'smfilter', 'gtime', 'cctl', 'sibling', 'aluwarps', 'ias', 'emit')), 'setup3 base: plain --remap build'
    p = BinaryPatcher(basep)
    sec = [s for s in p.sections if s[2] == meta['section']][0]
    ins = list(elf.iter_instructions(p.data, sec)); body = [b for _, b in ins]
    d, ex = body_range(body)
    template = next(b for b in body[d:ex] if low12(b) == 0x986)
    pr = probes(kind, meta, template)
    B, inserted = clone(body, d, ex, pr)
    A_ = body[d:ex + 2]
    disp = SCRATCH[kind]['disp']
    nd = len(dispatch(warp, disp, 0))
    bpath = d + nd + len(A_)
    new = body[:d] + dispatch(warp, disp, (bpath - (d + nd)) * 16) + A_ + B
    assert len(new) <= len(body), ('does not fit', len(new), len(body))
    new += [ctrl.NOP_BYTES] * (len(body) - len(new))
    for (off, _), b in zip(ins, new):
        p.data[off:off + 16] = b
    p.save(out)
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
    m = dict(meta)
    m.update(sampled=True, sample_kind=kind, sample_warp=warp, sample_slots=SLOTS[kind], base=os.path.abspath(basep), base_sha=sha0, body_start=d, dispatch_len=nd, bpath=bpath,
             inserted=inserted, sha256=sha)
    json.dump(m, open(out + '.layout.json', 'w'), indent=1)
    print('built %s: stage %d %s, sampled warp %d, base body %d, clone %d (%d probe instructions), %d of %d slots, sha256 %s'
          % (out, m['stage'], kind, warp, len(A_), len(B), len(inserted), bpath + len(B), len(body), sha))
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--base', required=True); a.add_argument('--out', required=True); a.add_argument('--warp', type=int, default=0)
    x = a.parse_args()
    sys.exit('clone.py: sampled warp timing was dropped on 2026-12-03 (F518, F522). check_seq refuses its builds. Code kept as a record; see model/results_sampled.md.')
    build(x.base, x.out, x.warp)

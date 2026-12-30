"""Checklist parts A and B (notes/SETUP3_CHECKLIST.md) on a patched setup3 binary.

    check_seq.py BIN        exit 0 and writes BIN.checked (its sha256) only if all pass

Stage 0 binaries must contain no TTU instruction at all. Stage 1 binaries must
contain exactly one fused group laid out as the SM89 rules require.
"""
import hashlib, json, re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
from eoss.binary.patcher import BinaryPatcher
from eoss.binary import elf
from eoss.isa.model import ISASpec
from eoss.tui.decode import Decoder

OPEN, FUSE, ST, GO, LD = 0x3d0, 0x9d4, 0x3d1, 0x3d3, 0x3d2   # SM89: TTUGO 0x3d3, TTULD 0x3d2
TTU = {OPEN, FUSE, ST, GO, LD}
W = lambda b: int.from_bytes(b, 'little')
low12 = lambda b: W(b) & 0xfff
bit = lambda b, n: (W(b) >> n) & 1
pred = lambda b: ((W(b) >> 12) & 7, (W(b) >> 15) & 1)   # (Pg, not)


# TTUCCTL variant builds (Jack, 2026-11-24: accept exactly these four by hash, nothing else): the checked cctl stage 1 build with one field of its one TTUCCTL changed.
_h = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'notes', 'cctl_variant_sha.json')   # private (notes/ is not in git); without it no variant is accepted
_hj = json.load(open(_h)) if os.path.exists(_h) else {'base': '', 'variants': {}}
CCTL_BASE_SHA = _hj['base']
CCTL_VARIANT_SHA = _hj['variants']
EDIT_VARIANT_SHA = _hj.get('edits', {})   # sha256 -> {name, base_file, base_sha}: Jack 2026-11-24, catalogue items 1 to 7, by hash only (private json; empty without it)
_OPEX = {(0, 0): 0, (0, 17): 17, (0, 18): 18, (1, 17): 49, (5, 17): 177}   # (batch_t, usched_info) -> 8 bit opex, from the spec's TABLES_opex_0


def _setf(b, hi_bit, lo_bit, v):
    w = int.from_bytes(b, 'little'); m = ((1 << (hi_bit - lo_bit + 1)) - 1) << lo_bit
    return ((w & ~m) | ((v << lo_bit) & m)).to_bytes(16, 'little')


def variant_edits(name, body, twin=None):
    """The ONLY changes a hashed edit variant may have against its checked base build: {instruction index: new 16 bytes}."""
    ix = lambda op: [i for i, b in enumerate(body) if low12(b) == op]
    tw = twin if twin is not None else body   # stage 0 twin variants (2026-12-28): a stage 0 build has no TTU group, so the edit is derived from its stage 1 twin (same layout outside the group) and applied at the same index
    ixt = lambda op: [i for i, b in enumerate(tw) if low12(b) == op]
    cc = ix(0x3d5); e = {}
    if name == 'F0_fuse0': assert len(cc) == 1; e[cc[0]] = _setf(body[ix(0x9d4)[0]], 44, 40, 0)          # TTUMACROFUSE with count 0 in place of the TTUCCTL
    elif name in ('P1', 'P2', 'P3'): assert len(cc) == 1; e[cc[0]] = _setf(body[cc[0]], 103, 102, int(name[1]))   # pm_pred
    elif name in ('O1', 'O2', 'O3', 'O4'):
        assert len(cc) == 1; v = _OPEX[{'O1': (0, 0), 'O2': (0, 18), 'O3': (1, 17), 'O4': (5, 17)}[name]]
        e[cc[0]] = _setf(_setf(body[cc[0]], 109, 105, v & 31), 124, 122, v >> 5)                         # (batch_t, usched_info) pair from the spec table
    elif name in ('W1', 'W2'): assert len(cc) == 1; e[cc[0]] = _setf(body[cc[0]], 121, 116, {'W1': 0b000010, 'W2': 0b111111}[name])   # req_bit_set
    elif name in ('S1', 'S2'):
        for i in ix(0x3d1): e[i] = _setf(body[i], 115, 113, {'S1': 2, 'S2': 1}[name])                    # every TTUST read scoreboard
    elif name == 'X1':
        for i in ix(0x3d1):
            if (int.from_bytes(body[i], 'little') >> 40) & 0xffff == 0xc0: e[i] = _setf(body[i], 15, 12, 0b1111)   # @!PT on the TTUST at 0xC0
    elif name == 'D1':
        for i in ix(0x3d0): e[i] = _setf(body[i], 72, 72, 0)                                             # TTUOPEN without DUAL
    elif name == 'D2':   # Jack 2026-12-06: the one non DUAL dualgo build, by its exact sha256 only (private json): TTUOPEN without DUAL in the checked --dualgo stage 1 build
        for i in ix(0x3d0): e[i] = _setf(body[i], 72, 72, 0)
    elif name == 'CH1':   # Jack 2026-12-30: the IAS group without the three stores that are predicated off on our ray path (0x100, 0x180, 0x190): fuse count 15 to 12, the later group slots move up, three NOPs at the end; every load and the CLOSE stay (same offsets, same order)
        from eoss.enc import control as _ctrl
        g = ix(0x3d0); assert len(g) == 1; g = g[0]; grp = list(body[g:g + 17]); assert len(grp) == 17 and [low12(b) for b in grp] == [0x3d0, 0x9d4] + [0x3d1] * 8 + [0x3d3] + [0x3d2] * 6
        off = lambda b: (int.from_bytes(b, 'little') >> 40) & 0xffff
        drop = [k for k in range(2, 10) if off(grp[k]) in (0x100, 0x180, 0x190)]; assert len(drop) == 3 and drop == [6, 7, 8], drop
        new = [grp[0], _setf(grp[1], 44, 40, 12)] + [b for k, b in enumerate(grp) if k >= 2 and k not in drop] + [_ctrl.NOP_BYTES] * 3; assert len(new) == 17
        for k in range(17):
            if new[k] != grp[k]: e[g + k] = new[k]
    elif name.startswith('W_'):   # word variation (Jack 2026-11-24): MOV32I of one constant into one source register of one ray store, in the last NOP before the first TTUOPEN
        _, so, k = name.split('_'); off = {'c0': 0xc0, 'd0': 0xd0, '40': 0x40, '50': 0x50}[so]; k = int(k)
        st = [i for i in ixt(0x3d1) if (int.from_bytes(tw[i], 'little') >> 40) & 0xffff == off]; assert len(st) == 1
        w = int.from_bytes(tw[st[0]], 'little'); rc, rb = (w >> 64) & 0xff, (w >> 32) & 0xff; reg = [rc, rc + 1, rb, rb + 1][k]
        const = {'c0': (0x3dcccccd, 0x3dcccccd, 0xc0000000, 0x3fc00000), '40': (0x3dcccccd, 0x3dcccccd, 0xc0000000, 0x3fc00000),
                 'd0': (0x3dcccccd, 0x3dcccccd, 0x40000000, 0x3f000000), '50': (0x3dcccccd, 0x3dcccccd, 0x40000000, 0x3f000000)}[so][k]   # 0.1 0.1 -2.0 1.5 / 0.1 0.1 2.0 0.5
        nop = [i for i in ixt(0x918) if i < ixt(0x3d0)[0]][-1]; tmpl = tw[ixt(0x802)[0]]
        assert twin is None or (body[nop] == tw[nop] and len(body) == len(tw))
        e[nop] = _setf(_setf(_setf(_setf(tmpl, 23, 16, reg), 63, 32, const), 109, 105, 15), 75, 72, 15)   # MOV32I Rreg, const; control = stall 15, no yield (as the NOP it replaces)
    else: raise KeyError(name)
    return e


def check_edit_variant(path, ent, sha):
    base = ent['base_file']; bd = open(base, 'rb').read()
    res = [('sha256 is on the list of approved edit variants', True, sha[:12]), ('base build sha256 is the recorded one', hashlib.sha256(bd).hexdigest() == ent['base_sha'], ent['base_sha'][:12])]
    res.append(('the base build passes check_seq (ALL PASS)', check(base), base))
    pv, pb = BinaryPatcher(path), BinaryPatcher(base); mv, mb = json.load(open(path + '.layout.json')), json.load(open(base + '.layout.json'))
    sv = [s for s in pv.sections if s[2] == mv['section']][0]; sb = [s for s in pb.sections if s[2] == mb['section']][0]
    iv = list(elf.iter_instructions(pv.data, sv)); ib = list(elf.iter_instructions(pb.data, sb))
    bodyb = [b for _, b in ib]; twb = None
    if ent.get('twin_file'):   # stage 0 twin of a stage 1 variant: the edit is the stage 1 variant's edit (derived from the stage 1 BASE twin, which must be the recorded one and pass check_seq)
        td = open(ent['twin_file'], 'rb').read(); ok_t = hashlib.sha256(td).hexdigest() == ent['twin_sha'] and check(ent['twin_file'])
        res.append(('the stage 1 twin base is the recorded one and passes check_seq', ok_t, ent['twin_file']))
        pt = BinaryPatcher(ent['twin_file']); st_ = [s for s in pt.sections if s[2] == json.load(open(ent['twin_file'] + '.layout.json'))['section']][0]; twb = [b for _, b in elf.iter_instructions(pt.data, st_)]
    exp = variant_edits(ent['name'], bodyb, twb)
    diff = {i for i in range(len(ib)) if iv[i][1] != ib[i][1]} if len(iv) == len(ib) else None
    if ent['name'] == 'CH1':   # the edited group itself, read from the variant file: shape and the A rules that matter for a session (the base passes the full check_seq above)
        W = lambda b: int.from_bytes(b, 'little'); lo = lambda b: W(b) & 0xfff; gi = [i for i, b in enumerate(iv) if lo(b[1]) == 0x3d0]; g = gi[0] if len(gi) == 1 else -1
        seq = [b for _, b in iv[g:g + 17]] if g >= 0 else []
        shape = len(seq) == 17 and [lo(b) for b in seq[:14]] == [0x3d0, 0x9d4] + [0x3d1] * 5 + [0x3d3] + [0x3d2] * 6 and all(lo(b) == 0x918 for b in seq[14:])
        okg = shape and ((W(seq[1]) >> 40) & 0x1f) == 12 and [(W(b) >> 40) & 0xffff for b in seq[2:7]] == [0, 0x40, 0x50, 0x80, 0x200] and [(W(b) >> 40) & 0xffff for b in seq[8:14]] == [0x300, 0x310, 0x320, 0x380, 0x3c0, 0x3d0]
        okg = okg and [i for i in range(8, 14) if (W(seq[i]) >> 74) & 1] == [13] and ((W(seq[13]) >> 12) & 7, (W(seq[13]) >> 15) & 1) == (7, 0) and not any((W(b) >> 72) & 1 for b in seq[1:]) and (W(seq[0]) >> 72) & 1
        okg = okg and not any(lo(b) in (0x3d0, 0x3d1, 0x3d2, 0x3d3, 0x3d4, 0x3d5, 0x9d4) for _, b in iv[g + 14:] if True) if g >= 0 else False
        res.append(('CH1 group: OPEN.DUAL, FUSE 12 = the 12 TTU slots that follow, 5 ST (0, 0x40, 0x50, 0x80, 0x200), GO, 6 LD in the base order, CLOSE on the last LD unpredicated, bit 72 only on OPEN, 3 NOPs, no TTU after', bool(okg), g))
    res.append(('every edited instruction decodes with 0 failed checks', all(Decoder(ISASpec.load(sm=89)).decode(0, iv[i][1]).n_failed == 0 for i in exp), sorted(exp)))
    res.append(('same instruction count and layout as the base', len(iv) == len(ib) and mv['section'] == mb['section'] and sv[:2] == sb[:2], (len(iv), len(ib))))
    res.append(('instructions that differ from the base are exactly the approved edit', diff is not None and bool(exp) and diff == set(exp) and all(bytes(iv[i][1]) == exp[i] for i in exp), (sorted(diff) if diff is not None else None, sorted(exp))))
    res.append(('the rest of the file is byte for byte the base', len(pv.data) == len(pb.data) and all(pv.data[k] == pb.data[k] for k in range(len(pb.data)) if not any(iv[i][0] <= k < iv[i][0] + 16 for i in exp)), ''))
    for n, good, info in res: print('%-55s %s %s' % (n, 'PASS' if good else 'FAIL', info))
    allok = all(r[1] for r in res)
    if allok: open(path + '.checked', 'w').write(sha)
    print('ALL PASS' if allok else 'FAILED', sha)
    return allok


def cctl_variant_bytes(name, base):
    lo, hi = int.from_bytes(base[:8], 'little'), int.from_bytes(base[8:], 'little')
    if name == 'V1_ivall0': hi &= ~(1 << (80 - 64))                  # ivall (bit 80) cleared
    elif name == 'V2_predoff': lo |= 1 << 15                          # @!PT (Pg_not bit 15)
    elif name == 'V3_srcrel0': hi &= ~(7 << (113 - 64))               # src_rel_sb (115:113) = 0
    elif name == 'V4_dstwr0': hi &= ~(7 << (110 - 64))                # dst_wr_sb (112:110) = 0
    return lo.to_bytes(8, 'little') + hi.to_bytes(8, 'little')


# TTUCCTL rate test (Jack's scoped approval, 2026-12-02; CLAUDE.md Safety): a kernel with NO TTU session whose only TTU instruction is one TTUCCTL.IVALL inside a counted loop.
# Only these (iterations, nanosleep ns) pairs are accepted: the single TTUCCTL and the periods of about 100, 10, 1 microseconds and back to back (model/proposal_ttucctl.md, Test A).
CCTLLOOP_APPROVED = {(1, 0), (50, 100000), (500, 10000), (5000, 1000), (150000, 0)}
ANY_TTU_OPCODES = {0x3d0, 0x3d1, 0x3d2, 0x3d3, 0x3d4, 0x3d5, 0x9d4}


def check_cctlloop(path, meta):
    import build_patch as BP
    data = open(path, 'rb').read(); sha = hashlib.sha256(data).hexdigest()
    res = []
    ok = lambda name, cond, info='': res.append((name, bool(cond), info))
    ok('K1 sha256 matches build', sha == meta['sha256'], sha)
    N, ns, stage = meta['cctlloop'], meta['cctlns'], meta['stage']
    ok('K2 (iterations, ns) is one of the approved pairs', (N, ns) in CCTLLOOP_APPROVED, (N, ns))
    archs = sorted(set(int(x) for x in re.findall(r'\.sm_(\d+)\.cubin', os.popen('cuobjdump -lelf %s' % path).read())))
    ok('K3 SM89 only, stage 0 or 1', archs == [89] and meta.get('sm', 89) == 89 and stage in (0, 1), (archs, stage))
    p = BinaryPatcher(path)
    hits = [(s[2], off, b) for s in p.sections for off, b in elf.iter_instructions(p.data, s) if low12(b) in ANY_TTU_OPCODES]
    sec = [s for s in p.sections if s[2] == meta['section']]
    ok('K4 one ttu_one section', len(sec) == 1 and meta['section'].endswith('.ttu_one'))
    body = [b for _, b in elf.iter_instructions(p.data, sec[0])]
    top = meta['group_index']
    if stage == 0:
        ok('K5 stage 0: no TTU instruction anywhere in the binary', not hits, len(hits))
    else:
        ok('K5 stage 1: exactly one TTU instruction in the whole binary, a TTUCCTL in ttu_one at the loop top',
           len(hits) == 1 and hits[0][0] == meta['section'] and low12(hits[0][2]) == 0x3d5 and low12(body[top]) == 0x3d5, [(h[0][-12:], hex(low12(h[2]))) for h in hits])
        ok('K6 TTUCCTL bytes equal the EoSS encoder output, ivall bit 80, unpredicated', bytes(body[top]) == BP.ttuccttl_bytes() and bit(body[top], 80) and pred(body[top]) == (7, 0))
    ex = next(i for i, b in enumerate(body) if low12(b) == 0x94d and pred(b) == (7, 0))
    dec = Decoder(ISASpec.load(sm=89))
    fails = [i for i in range(ex) if dec.decode(0, body[i]).n_failed]
    ok('K7 body decodes with 0 failed checks up to EXIT', not fails, fails[:5])
    # the loop, written out here instruction by instruction
    nop15 = BP.ctrl.write_control(BP.ctrl.NOP_BYTES, stall=15)
    want = [BP.ttuccttl_bytes() if stage == 1 else BP.ctrl.NOP_BYTES] + [nop15] * 4 + ([BP.nanosleep_pt(ns)] if ns else [])
    want += [BP.iadd3_imm(88, 88, 0xffffffff, 6), BP.lop3(0, 88, 255, 255, 0xfc, 13, pu=5)]
    bra = top + len(want)
    ok('K8 loop body: TTUCCTL (stage 0 NOP), 4 stall 15 NOPs, NANOSLEEP ns if any, counter minus 1, P5 = counter != 0', body[top:bra] == want, top)
    ok('K9 then one backward @P5 BRA to the loop top', bytes(body[bra]) == bytes(BP.bra_back(5, 7, (top - (bra + 1)) * 16)), bra)
    ok('K10 right before the loop: global timer, clock, counter = N (the recorded iterations)',
       body[top - 3:top] == [BP.cs2r_globaltimer(meta['gt'][0]), BP.cs2r_clock(meta['clk'][0]), BP.iadd3_imm(88, 255, N, 6)], N)
    brs = [i for i in range(ex) if low12(body[i]) in (0x947, 0x949, 0x943, 0x945, 0x941)]
    ok('K11 no other branch, call or convergence instruction before the final EXIT', brs == [bra], brs)
    ok('K12 no barrier and no atomic before the final EXIT', not [i for i in range(ex) if low12(body[i]) in (0xb1d, 0x98e, 0x9a8)])
    pex = [i for i in range(ex) if low12(body[i]) == 0x94d]
    ok('K13 one predicated EXIT (the SM filter: S2R SR_VIRTUALSMID, two compares) before the loop',
       len(pex) == 1 and pex[0] < top - 3 and pred(body[pex[0]]) != (7, 0) and low12(body[pex[0] - 3]) == 0x919 and ((W(body[pex[0] - 3]) >> 72) & 0xff) == 0x43
       and low12(body[pex[0] - 2]) == 0x20c and low12(body[pex[0] - 1]) == 0x20c, pex)
    ok('K14 ends with EXIT and BRA self, then only NOP padding', low12(body[ex + 1]) == 0x947 and all(low12(b) == 0x918 for b in body[ex + 2:]))
    regs = int(next(l for l in os.popen('cuobjdump --dump-resource-usage %s' % path).read().split('Function ttu_one:')[1].split('\n') if 'REG:' in l).split('REG:')[1].split()[0])
    ok('K15 declared registers >= 98, no stack', regs >= 98 and 'STACK:0' in os.popen('cuobjdump --dump-resource-usage %s' % path).read().split('Function ttu_one:')[1].split('\n')[1], regs)
    for name, good, info in res: print('%-55s %s %s' % (name, 'PASS' if good else 'FAIL', info))
    allok = all(r[1] for r in res)
    if allok: open(path + '.checked', 'w').write(sha)
    print('ALL PASS' if allok else 'FAILED', sha)
    return allok


# Sampled warp timing builds (bittu/sample/clone.py): dispatch | A = the checked base body | B = a clone of it with clock probes. Every rule is checked against the base file,
# which must itself pass check_seq; each thread runs exactly one of A and B, so each executed sequence is the base's.
def check_sampled(path, meta):
    import build_patch as BP
    from ttu.rehost import asm as A
    data = open(path, 'rb').read(); sha = hashlib.sha256(data).hexdigest()
    res = []
    ok = lambda name, cond, info='': res.append((name, bool(cond), info))
    ok('S1 sha256 matches build', sha == meta['sha256'], sha)
    base = meta['base']; bd = open(base, 'rb').read(); mb = json.load(open(base + '.layout.json'))
    ok('S2 base file is the recorded one', hashlib.sha256(bd).hexdigest() == meta['base_sha'], base)
    ok('S2 base passes check_seq (ALL PASS)', not mb.get('sampled') and check(base), base)
    kind = 'loop' if mb.get('rtnn') else 'single'
    archs = sorted(set(int(x) for x in re.findall(r'\.sm_(\d+)\.cubin', os.popen('cuobjdump -lelf %s' % path).read())))
    ok('S3 SM89, same stage and kind as the base, base has no clock read of its own', archs == [89] and meta['stage'] == mb['stage'] and meta['sample_kind'] == kind and not mb.get('clock') and (kind == 'single' or mb.get('timing')), (archs, kind))
    p, pb = BinaryPatcher(path), BinaryPatcher(base)
    sv = [s for s in p.sections if s[2] == mb['section']][0]; sb = [s for s in pb.sections if s[2] == mb['section']][0]
    iv = list(elf.iter_instructions(p.data, sv)); ib = list(elf.iter_instructions(pb.data, sb))
    body = [b for _, b in iv]; bb = [b for _, b in ib]
    outside = lambda data_, instrs: bytes(data_[:instrs[0][0]]) + bytes(data_[instrs[-1][0] + 16:])
    ok('S4 same instruction count; the file outside ttu_one is byte for byte the base', len(body) == len(bb) and len(p.data) == len(pb.data) and outside(p.data, iv) == outside(pb.data, ib))
    d = next(i for i, b in enumerate(bb) if low12(b) in (0x625, 0x825))
    ex = next(i for i, b in enumerate(bb) if low12(b) == 0x94d and pred(b) == (7, 0))
    n = ex + 2 - d; w = meta['sample_warp']
    ok('S5 nothing but NOPs after the base EXIT and BRA self', all(low12(b) == 0x918 for b in bb[ex + 2:]))
    # dispatch, rebuilt here
    rd, rt = (122, 123) if kind == 'loop' else (50, 51)
    nd = 5 if w == 0 else 7
    bpath = d + nd + n
    want = [BP.ctrl.write_control(BP.s2r_sr(rd, 0x21), stall=8), BP.ctrl.write_control(BP.ctrl.NOP_BYTES, wt_bar=0x3f, stall=2), BP.lop3_abs_imm(7, rd, rd, 0xffffffe0, 6)]
    if w: want += [BP.iadd3_imm(rt, 255, 32 * w, 6), BP.lop3(rd, rd, rt, 255, 0x3c, 6)]
    want += [BP.lop3(0, rd, 255, 255, 0xfc, 13, pu=2), BP.B(W(BP.bra_fwd(2, 7, (bpath - (d + nd)) * 16)) | (1 << 15))]
    ok('S6 prologue unchanged, then exactly the warp uniform dispatch (TID.X & ~31, @!P2 BRA to the clone)', 0 <= w < 32 and body[:d] == bb[:d] and body[d:d + nd] == want, (d, nd, w))
    ok('S7 section A is the base body byte for byte', body[d + nd:bpath] == bb[d:ex + 2])
    ins = meta['inserted']; blen = n + len(ins); B = body[bpath:bpath + blen]
    ok('S8 after the clone only NOP padding', all(low12(b) == 0x918 for b in body[bpath + blen:]))
    keep = [k for k in range(blen) if k not in set(ins)]
    ok('S9 clone = base body plus the listed insertions', len(keep) == n and len(B) == blen and len(set(ins)) == len(ins), (len(keep), n))
    # where[i]: clone index that a branch to base instruction i must reach (first inserted instruction before i)
    where = {}
    for j, k in enumerate(keep):
        s = k
        while s - 1 in set(ins): s -= 1
        where[d + j] = s
    bad = []
    for j, k in enumerate(keep):
        i = d + j; a, c = bb[i], B[k]
        if low12(a) in (0x949, 0x943): bad.append((i, 'unsupported'))
        if low12(a) in (0x947, 0x945) and i != ex + 1:
            off = lambda x: ((W(x) >> 32) & 0xffffffff) - (1 << 32 if (W(x) >> 63) & 1 else 0)
            t = i + 1 + off(a) // 16
            mask = ~((0xffffffff << 32) | ((0x3ffff << 64) if low12(a) == 0x947 else 0))
            signok = low12(a) != 0x947 or ((W(c) >> 64) & 0x3ffff) == (0x3ffff if off(c) < 0 else 0)
            if not (d <= t <= ex and (W(a) & mask) == (W(c) & mask) and k + 1 + off(c) // 16 == where[t] and off(c) % 16 == 0 and signok): bad.append((i, 'branch'))
        elif a != c: bad.append((i, 'bytes'))
    ok('S10 every other cloned instruction is byte for byte the base; branches reach the same instruction', not bad, bad[:4])
    # the inserted instructions
    pr = [46, 47, 48, 49] if kind == 'single' else [110, 111, 112, 113, 114, 115]
    stores = [b for b in bb[d:ex] if low12(b) == 0x986]; tmpl = stores[0]
    st_ = lambda reg, slot: BP.field(BP.field(tmpl, 32, reg), 40, 4 * slot, 24)
    exk = keep[ex - d]; g = mb['group_index']
    block = lambda i: B[where[i]:keep[i - d]]
    if kind == 'single':
        exp = {g: [BP.cs2r_clock(46)], g + 20: [BP.cs2r_clock(48)], ex: [st_(46, 84), st_(47, 85), st_(48, 86), st_(49, 87)]}
    else:
        c8 = lambda r: BP.ctrl.write_control(BP.cs2r_clock(r), stall=8)
        exp = {mb['loop_top'] - 2: [A.iadd3_imm(110, A.RZ, 0), A.iadd3_imm(111, A.RZ, 0), c8(112)],
               g + 20: [c8(114), A.iadd3(110, 110, 112, stall=2), A.iadd3(111, 111, 114, stall=2)], mb['loop_bra']: [c8(112)], ex: [st_(110, 8), st_(111, 9)]}
    got = {i: block(i) for i in range(d, ex + 2) if block(i)}
    ok('S11 the insertions are exactly the clock probes at their positions (rebuilt here), none inside the group', got == exp and sum(map(len, exp.values())) == len(ins)
       and not [i for i in exp if g < i < g + 19], sorted(got))
    # registers: the base never names a probe or dispatch register, nor its neighbour below (pair operands)
    full = os.popen('cuobjdump -sass %s' % base).read()
    asm_ = full.split('Function : ttu_one\n', 1)[1].split('Function : ')[0] if full.count('Function : ttu_one\n') == 1 else ''
    used = {int(x) for x in re.findall(r'\bR(\d+)\b', asm_)}
    for t in bb:   # TTU operands are read from the instruction fields too (the disassembler need not name them): TTUST Rb, Rc; TTULD Rd, Rd2 (pairs)
        if low12(t) in (ST, LD):
            for r in (((W(t) >> (32 if low12(t) == ST else 16)) & 0xff), (W(t) >> 64) & 0xff):
                if r != 255: used |= {r, r + 1}
    mine = set(pr) | {rd, rt}
    clash = sorted(r for r in mine if r in used or r - 1 in used)
    ru = os.popen('cuobjdump --dump-resource-usage %s' % path).read().split('Function ttu_one:')[1].split('\n')
    regs = int(ru[1].split('REG:')[1].split()[0]) if 'REG:' in ru[1] else int(next(l for l in ru if 'REG:' in l).split('REG:')[1].split()[0])
    ok('S12 probe and dispatch registers are unused by the base and inside the declared count', asm_.count('/*') > 20 and not clash and max(mine) + 2 < regs, (clash, regs))
    hits = [(s[2], off) for s in p.sections for off, b in elf.iter_instructions(p.data, s) if low12(b) in ANY_TTU_OPCODES]
    if meta['stage'] == 0:
        ok('S13 stage 0: no TTU instruction anywhere', not hits, len(hits))
    else:
        ta = d + nd + (g - d); tb = bpath + keep[g - d]
        grp = bb[g:g + 19]
        wanth = [(mb['section'], iv[t + k][0]) for t in (ta, tb) for k in range(19)]
        ok('S13 stage 1: exactly two copies of the base group (one per path), nowhere else', sorted(hits) == sorted(wanth) and body[ta:ta + 19] == grp and body[tb:tb + 19] == grp, len(hits))
        n_ = (W(grp[1]) >> 40) & 0x1f
        ok('S13 each copy: TTUOPEN, FUSE N, N TTU instructions, bit 74 on the last and only there, unpredicated close', low12(grp[0]) == OPEN and low12(grp[1]) == FUSE and n_ == 17
           and all(low12(b) in (ST, GO, LD) for b in grp[2:]) and [k for k, b in enumerate(grp[2:]) if low12(b) == LD and bit(b, 74)] == [16] and pred(grp[18]) == (7, 0))
    dec = Decoder(ISASpec.load(sm=89))
    fails = [i for i in range(bpath + blen) if dec.decode(0, body[i]).n_failed]
    ok('S14 dispatch, A and the clone decode with 0 failed checks', not fails, fails[:5])
    for name, good, info in res: print('%-55s %s %s' % (name, 'PASS' if good else 'FAIL', info))
    allok = all(r[1] for r in res)
    if allok: open(path + '.checked', 'w').write(sha)
    print('ALL PASS' if allok else 'FAILED', sha)
    return allok


def check(path):
    meta = json.load(open(path + '.layout.json'))
    if meta.get('sampled'):   # sampled warp timing dropped 2026-12-03 (F518, F522): two-copy builds are refused, so run.py cannot launch one
        print('FAILED: sampled (two-copy) builds were dropped (F518); not runnable'); return False
    if 'cctlloop' in meta: return check_cctlloop(path, meta)
    data = open(path, 'rb').read()
    sha = hashlib.sha256(data).hexdigest()
    res = []
    ok = lambda name, cond, info='': res.append((name, bool(cond), info))
    if sha in EDIT_VARIANT_SHA: return check_edit_variant(path, dict(EDIT_VARIANT_SHA[sha], name=EDIT_VARIANT_SHA[sha]['name']), sha)
    variant = CCTL_VARIANT_SHA.get(sha) if meta.get('cctl') and meta.get('stage') == 1 and meta['sha256'] == CCTL_BASE_SHA else None   # by hash only
    ok('sha256 matches build', sha == meta['sha256'] or variant, sha)
    p = BinaryPatcher(path)
    # every .text section of every cubin: TTU opcodes only inside ttu_one's group
    hits = []
    for s in p.sections:
        for off, b in elf.iter_instructions(p.data, s):
            if low12(b) in TTU:
                hits.append((s[2], off, b))
    sec = [s for s in p.sections if s[2] == meta['section']]
    ok('one ttu_one section', len(sec) == 1)
    body = [b for _, b in elf.iter_instructions(p.data, sec[0])]
    # hardening (2026-11-19): the checker must not guess the architecture, skip the SM120 dump comparison, or accept a layout it does not model
    archs = sorted(set(int(x) for x in re.findall(r'\.sm_(\d+)\.cubin', os.popen('cuobjdump -lelf %s' % path).read())))
    SM = meta.get('sm', 89)
    early = []
    if 'sm' not in meta and archs != [89]:
        early.append(('H1 layout has no sm field and the binary is not SM89 only', 'cubin archs %s' % archs))
    if 'sm' in meta and archs != [meta['sm']]:
        early.append(('H1 layout sm field equals the binary cubin arch', 'sm %s, cubin archs %s' % (meta['sm'], archs)))
    if SM == 120 and len(sys.argv) < 3:
        early.append(('H2 SM120 needs the dump argument (A10 compares the group with the SM120 dump)', 'check_seq.py BIN DUMP'))
    if SM == 120 and meta.get('ias'):
        early.append(('H3 ias on SM120 is not supported (the SM120 A13 rules model the GAS group only)', 'ias'))
    if SM == 75 and (len(sys.argv) < 3 or not meta.get('ias')):   # Cashman-laptop (2026-12-14): only the SM75 IAS group is ported (Jack), and A10 needs the SM75 IAS dump
        early.append(('H4 SM75: only --ias builds, and the SM75 IAS dump argument is required (A10)', 'check_seq.py BIN notes/sm75/setup4/ias_20261214T210758_m10000.bin'))
    if early:
        for name, info in early:
            print('%-55s FAIL %s' % (name, info))
        print('FAILED', sha)
        return False
    def sbo(b):   # signed branch offset in bytes from the next instruction: SM89 bits 63:32; SM120 v = bits 23:16 | (signed bits 63:34) << 8, in 4 byte words
        w = W(b)
        if SM == 120:
            hi = (w >> 34) & 0x3fffffff; hi -= (1 << 30) if hi >> 29 else 0
            return 4 * ((((w >> 16) & 0xff)) | (hi << 8))
        o = (w >> 32) & 0xffffffff
        return o - (1 << 32 if o >> 31 else 0)
    dec = Decoder(ISASpec.load(sm=89 if SM == 75 else SM))   # SM75: EoSS has no SM75 spec; the SM89 spec stands in (the live SM75 group decodes with 0 failed checks under it, F902), and A14 below checks with NVIDIA's SM75 disassembler
    ex = next(i for i, b in enumerate(body) if low12(b) == 0x94d and pred(b) == (7, 0))   # the unpredicated EXIT
    fails = [i for i in range(ex) if dec.decode(0, body[i]).n_failed]
    if SM == 75:   # 2026-12-14: the SM89 spec cannot judge nvcc's SM75 template LDG/STG (opcodes 0x381 / 0x386, SM75 forms). Exempt ONLY those, and only when NVIDIA's SM75
        # disassembler prints exactly the slot form: LDG.E.STRONG.SYS Rk, [R92+4k] (k = slot, input pointer R92) or STG.E.STRONG.SYS [R4+4k], Rk. Everything else must pass the SM89 spec.
        import subprocess, tempfile
        def _sm75_text(b):
            with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
                fp = os.path.join(td, 'i.bin'); open(fp, 'wb').write(b)
                r = subprocess.run([os.path.expanduser('~/opt/cuda-12.8/bin/nvdisasm'), '-b', 'SM75', fp], capture_output=True, text=True)
            t = [l for l in r.stdout.splitlines() if '/*0000*/' in l]
            return re.sub(r'\s+', ' ', t[0].split('*/', 1)[1].split(';')[0]).strip() if t else ''
        def _slot_form(b):
            t = _sm75_text(b)
            ip = meta.get('in_ptr', 92); pm = {int(k): v for k, v in meta.get('regmap', {}).items()}
            m = re.fullmatch(r'LDG\.E\.STRONG\.SYS R(\d+), \[R%d(?:\+0x([0-9a-f]+))?\]' % ip, t) if low12(b) == 0x381 else re.fullmatch(r'STG\.E\.STRONG\.SYS \[R4(?:\+0x([0-9a-f]+))?\], R(\d+)', t) if low12(b) == 0x386 else None
            if not m: return False
            reg, off = (int(m.group(1)), int(m.group(2) or '0', 16)) if low12(b) == 0x381 else (int(m.group(2)), int(m.group(1) or '0', 16))
            return off % 4 == 0 and reg == pm.get(off // 4, off // 4)
        exempt = [i for i in fails if low12(body[i]) in (0x381, 0x386) and _slot_form(body[i])]
        ok('A1 SM75: the only SM89 spec failures are template LDG/STG that nvdisasm -b SM75 prints in their slot form (Rk at byte 4k)', len(exempt) == len(fails), [i for i in fails if i not in exempt][:5])
        fails = [i for i in fails if i not in exempt]
    ok('A1 body decodes with 0 failed checks up to EXIT', not fails, fails[:5])
    if SM == 75:   # A14 (2026-12-14): every instruction up to EXIT and its BRA self, with TTU instructions replaced by NOP, disassembles with nvdisasm -b SM75 as one sequence (no illegal or unknown encoding)
        import subprocess, tempfile
        nop = (0x7918).to_bytes(8, 'little') + (0x000fc00000000000).to_bytes(8, 'little')
        seq = b''.join(nop if low12(b) in TTU else b for b in body[:ex + 2])
        with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
            fp = os.path.join(td, 'b.bin'); open(fp, 'wb').write(seq)
            r = subprocess.run([os.path.expanduser('~/opt/cuda-12.8/bin/nvdisasm'), '-b', 'SM75', fp], capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if re.search(r'/\*[0-9a-f]{4}\*/', l)]
        ok('A14 SM75: body up to EXIT disassembles with nvdisasm -b SM75 (TTU as NOP)', r.returncode == 0 and len(lines) == ex + 2, (r.returncode, len(lines), ex + 2, r.stderr.strip()[:80]))
        if meta['stage'] == 1:
            gi0 = meta['group_index']
            txt = [re.sub(r'\s+', ' ', l.split('*/', 1)[1].split(';')[0]).strip() for l in lines[:gi0]]
            isx = [t for t in txt if t.startswith('ISETP') or ' P0,' in t or t.startswith('@') and not t.startswith('@P0 TTU')]
            pm = {int(k): v for k, v in meta.get('regmap', {}).items()}; ph = lambda r: pm.get(r, r)
            fresh = 'ISETP.NE.AND P0, PT, R%d, 0x1, PT' % ph(90)
            want_p = (['ISETP.NE.AND P1, PT, R%d, R%d, PT' % (ph(20), ph(18)), 'ISETP.NE.AND P0, PT, R%d, R%d, PT' % (ph(20), ph(19)), '@P0 EXIT P1'] if meta.get('smfilter') else [])
            isy = [t for t in isx if not t.startswith('@P1 NANOSLEEP ')]
            nsl = len(isx) - len(isy)
            ng = len(meta.get('groups') or [gi0])
            ok('A14 SM75: before the timed group, P0 is written or predicated only by: the SM filter (if built), one @P1 NANOSLEEP (if built), and ISETP.NE.AND P0, PT, R90, 0x1, PT (R90 = 0: P0 true) once per session',
               isy == want_p + [fresh] * ng and nsl == (1 if meta.get('sleepb') else 0), isx)
        # A15 (2026-12-14): timer reads. Every CS2R in the body, by position and text: SR_GLOBALTIMERLO into R80 before the group start and R82 after the group end (--gtime),
        # SR_CLOCKLO into R84 before and R86 after (--clock); none other. Their 64 bit destinations never overlap a register the group (or its reload of inputs) uses.
        gi0 = meta['group_index']; glen = 17
        txt_all = [re.sub(r'\s+', ' ', l.split('*/', 1)[1].split(';')[0]).strip() for l in lines]
        cs = [(i, t) for i, t in enumerate(txt_all) if t.startswith('CS2R')]
        (c0, c1), (t0, t1) = meta.get('clk', [84, 86]), meta.get('gt', [80, 82])
        pm = {int(k): v for k, v in meta.get('regmap', {}).items()}
        ok('A15 SM75: the layout clock and timer registers are R84, R86, R80, R82 through the register map', [c0, c1, t0, t1] == [pm.get(r, r) for r in (84, 86, 80, 82)], (c0, c1, t0, t1))
        want = ([(lambda i: i < gi0, 'CS2R R%d, SR_GLOBALTIMERLO' % t0)] if meta.get('gtime') else []) + ([(lambda i: i < gi0, 'CS2R R%d, SR_CLOCKLO' % c0)] if meta.get('clock') else []) \
             + ([(lambda i: i >= gi0 + glen, 'CS2R R%d, SR_CLOCKLO' % c1)] if meta.get('clock') else []) + ([(lambda i: i >= gi0 + glen, 'CS2R R%d, SR_GLOBALTIMERLO' % t1)] if meta.get('gtime') else [])
        ok('A15 SM75: timer reads are exactly the expected CS2R on the right side of the group', len(cs) == len(want) and all(f(i) and t == w for (i, t), (f, w) in zip(cs, want)), cs)
        grp_regs = set()
        for b in body[gi0:gi0 + glen]:
            for lo in ((32, 64) if low12(b) == ST else (16, 64) if low12(b) == LD else ()):
                r = (W(b) >> lo) & 0xff
                if r != 255: grp_regs |= {r, r + 1}
        tdst = set()
        for i, t in cs:
            r = int(re.match(r'CS2R R(\d+),', t).group(1)); tdst |= {r, r + 1}
        ok('A15 SM75: timer registers do not overlap any group register', not (tdst & grp_regs), sorted(tdst & grp_regs))
    if meta.get('aluwarps'):   # Sched_2: the ALU path (after the main EXIT and BRA self) is checked as well
        ap = meta['apath']; alast = next(i for i in range(ap, len(body)) if low12(body[i]) == 0x94d and pred(body[i]) == (7, 0))
        afails = [i for i in range(ap, alast + 2) if dec.decode(0, body[i]).n_failed]
        ok('A1 the ALU path decodes with 0 failed checks up to its EXIT and BRA self', not afails, afails[:5])
    g = meta['group_index']
    groups = meta.get('groups') or [g]
    ok('layout: the timed group is the last session', groups[-1] == g, groups)
    if meta['stage'] == 0:
        ok('stage 0: no TTU instruction anywhere', not hits, len(hits))
    else:
        ok('A2/A9 TTU only in ttu_one', all(h[0] == meta['section'] for h in hits))
        opens = [i for i, b in enumerate(body) if low12(b) == OPEN]
        ok('A2 one TTUOPEN per session, each at its session start', opens == groups, (opens, groups))
        total = 0
        for si, gi in enumerate(groups):
            tag = 'session %d: ' % si
            n = (W(body[gi + 1]) >> 40) & 0x1f
            ok(tag + 'A3 TTUMACROFUSE right after TTUOPEN', low12(body[gi + 1]) == FUSE, n)
            grp = body[gi + 2:gi + 2 + n]
            ok(tag + 'A4 next N are all TTU (ST, GO, LD)', len(grp) == n and all(low12(b) in (ST, GO, LD) for b in grp), n)
            ok(tag + 'A5 instruction after the group is not TTU', low12(body[gi + 2 + n]) not in TTU)
            kinds = [low12(b) for b in grp]
            shape = [ST] * 10 + [GO] + [ST] * 10 + [GO] + [LD] * 6 if meta.get('dualgo') else [ST] * 10 + [GO] + [LD] * 6
            if meta.get('ias'): shape = [ST] * 8 + [GO] + [LD] * 6   # F91 IAS group: fuse count 15
            if meta.get('cesar8'): shape = [ST] * (4 if meta['cesar8'] == 1 else 6) + [GO] + [LD] * 3   # non dual session after Cesar's SM120 layout (Jack 2026-11-24)
            ok(tag + ('C8 group is %d ST, GO, 3 LD (non dual, Cesar layout)' % (4 if meta['cesar8'] == 1 else 6) if meta.get('cesar8') else 'A4 group is 10 ST, GO, 10 ST, GO, 6 LD (dualgo)' if meta.get('dualgo') else 'A4 group is 8 ST, GO, 6 LD (IAS)' if meta.get('ias') else 'A4 group is 10 ST, then 1 GO, then 6 LD'), kinds == shape, kinds)
            if SM == 120:   # A13 (SM120 GAS group, pc14): the shape read from the SM120 live OptiX code (notes/protocol.md SM120): store offsets, load offsets, predicates, DUAL open, fuse 17, and the group equal to the dump's bytes
                offs = lambda b: (W(b) >> 40) & 0xffff
                ok(tag + 'A13 SM120 store offsets 0xC0, 0xD0, 0x200, 0x100, 0x180, 0x190, 0, 0x40, 0x50, 0x80', [offs(b) for b in grp[:10]] == [0xc0, 0xd0, 0x200, 0x100, 0x180, 0x190, 0, 0x40, 0x50, 0x80], [hex(offs(b)) for b in grp[:10]])
                ok(tag + 'A13 SM120 load offsets 0x300 0x310 0x320 0x380 0x3C0 0x3D0', [offs(b) for b in grp[11:]] == [0x300, 0x310, 0x320, 0x380, 0x3c0, 0x3d0], [hex(offs(b)) for b in grp[11:]])
                ok(tag + 'A13 SM120 predicates: @P0 on 0xC0 0xD0, @!P0 on 0x200, @P0 on 0x100 0x180 0x190, the other stores, GO and loads unpredicated',
                   [pred(b) for b in grp[:10]] == [(0, 0), (0, 0), (0, 1), (0, 0), (0, 0), (0, 0)] + [(7, 0)] * 4 and all(pred(b) == (7, 0) for b in grp[10:]), [pred(b) for b in grp])
                ok(tag + 'A13 SM120 fuse count is 17 and the open is TTUOPEN.DUAL (bit 72 on the open only)', n == 17 and bit(body[gi], 72) == 1, (n, bit(body[gi], 72)))
            if meta.get('ias'):   # A13 (IAS only): the F91 shape, in the harness's own (possibly remapped) registers: store and load offsets, which stores are predicated and how
                offs = lambda b: (W(b) >> 40) & 0xffff
                ok(tag + 'A13 IAS store offsets 0, 0x40, 0x50, 0x80, 0x100, 0x180, 0x190, 0x200', [offs(b) for b in grp[:8]] == [0, 0x40, 0x50, 0x80, 0x100, 0x180, 0x190, 0x200], [hex(offs(b)) for b in grp[:8]])
                ok(tag + 'A13 IAS load offsets 0x300 0x310 0x320 0x380 0x3C0 0x3D0', [offs(b) for b in grp[9:]] == [0x300, 0x310, 0x320, 0x380, 0x3c0, 0x3d0], [hex(offs(b)) for b in grp[9:]])
                ok(tag + 'A13 IAS predicates: four stores unpredicated, then three @!P0 (0x100, 0x180, 0x190) and one @P0 (0x200); GO and loads unpredicated',
                   [pred(b) for b in grp[:8]] == [(7, 0)] * 4 + [(0, 1)] * 3 + [(0, 0)] and all(pred(b) == (7, 0) for b in grp[8:]), [pred(b) for b in grp])
                ok(tag + 'A13 IAS fuse count is 15', n == 15, n)
            lds = [i for i, b in enumerate(grp) if low12(b) == LD]
            close = [i for i in lds if bit(grp[i], 74)]
            ok(tag + 'A6 exactly one TTULD with bit 74, and it is last', close == [n - 1] and lds[-1] == n - 1, close)
            ok(tag + 'A7 CLOSE unpredicated', pred(grp[-1]) == (7, 0), pred(grp[-1]))
            ok(tag + 'A8 bit 72 only on TTUOPEN', not any(bit(b, 72) for b in grp))
            if meta.get('emit'):   # rehosting (Jack 2026-11-24): a group emitted by the EoSS encoder. Rules E1 to E4 are written out here on purpose (a second copy of the table, not imported from the emitter) so an emitter bug cannot pass its own check.
                from ttu.rehost import emit_group as EG
                offs_e = lambda b: (W(b) >> 40) & 0xffff
                ctl = lambda b: ((W(b) >> 105) & 0xf, (W(b) >> 109) & 1, (W(b) >> 110) & 7, (W(b) >> 113) & 7, (W(b) >> 116) & 0x3f)   # stall, yield, write sb, read sb, wait mask
                bad_modes = [k for k in ('ias', 'dualgo', 'cesar8', 'remap', 'loop', 'outer', 'sibling', 'twice', 'cctl', 'aluwarps', 'slim', 'stream', 'delay', 'sibccctl', 'ownccctl', 'decoy') if meta.get(k)]
                ok(tag + 'E1 emit build is a plain SM89 GAS group: no other group changing mode', SM == 89 and not bad_modes and n == 17, bad_modes)
                ok(tag + 'E2 the 19 instructions equal ttu/rehost/emit_group.group() regenerated now from the encoder', body[gi:gi + 19] == EG.group())
                st_o = [0xc0, 0xd0, 0x200, 0x100, 0x180, 0x190, 0, 0x40, 0x50, 0x80]
                st_p = [(0, 0), (0, 0), (0, 1), (0, 0), (0, 0), (0, 0), (7, 0), (7, 0), (7, 0), (7, 0)]
                st_r = [(52, 56), (30, 46), (54, 34), (54, 34), (32, 70), (2, 44), (62, 68), (12, 82), (16, 14), (58, 60)]   # (Rb, Rc)
                ld_o = [0x300, 0x310, 0x320, 0x380, 0x3c0, 0x3d0]; ld_r = [(44, 32), (30, 68), (2, 255), (34, 62), (56, 58), (60, 70)]   # (Rd, Rd2)
                fr = lambda b, lo: (W(b) >> lo) & 0xff
                ok(tag + 'E3 stores: offsets, predicates, Rb and Rc exactly the checked set (9 execute with P0 true, 0x200 does not)',
                   [offs_e(b) for b in grp[:10]] == st_o and [pred(b) for b in grp[:10]] == st_p and [(fr(b, 32), fr(b, 64)) for b in grp[:10]] == st_r, [hex(offs_e(b)) for b in grp[:10]])
                ok(tag + 'E3 loads: offsets, Rd and Rd2 exactly the checked set, all unpredicated, TTUGO unpredicated, OPEN has the DUAL bit and is unpredicated',
                   [offs_e(b) for b in grp[11:]] == ld_o and [(fr(b, 16), fr(b, 64)) for b in grp[11:]] == ld_r and all(pred(b) == (7, 0) for b in grp[10:]) and bit(body[gi], 72) == 1 and pred(body[gi]) == (7, 0), [hex(offs_e(b)) for b in grp[11:]])
                ok(tag + 'E4 control: OPEN stall 6, FUSE stall 4 (all yield), stores read sb 0, loads write sb 1, close stall 2, no waits, no other scoreboards',
                   ctl(body[gi]) == (6, 1, 7, 7, 0) and ctl(body[gi + 1]) == (4, 1, 7, 7, 0) and all(ctl(b) == (1, 1, 7, 0, 0) for b in grp[:10]) and ctl(grp[10]) == (1, 1, 7, 7, 0)
                   and all(ctl(b) == (1, 1, 1, 7, 0) for b in grp[11:16]) and ctl(grp[16]) == (2, 1, 1, 7, 0), [ctl(b) for b in grp])
            if meta.get('cesar8'):   # the only new rules (Jack 2026-11-24): fuse 8 (form 1) or 10 (form 2), the exact store and load offsets, predicates, an OPEN WITHOUT DUAL, close last
                c8 = meta['cesar8']; offs8 = lambda b: (W(b) >> 40) & 0xffff
                ok(tag + 'C8 fuse count is %d' % (8 if c8 == 1 else 10), n == (8 if c8 == 1 else 10), n)
                ok(tag + 'C8 store offsets', [offs8(b) for b in grp[:n - 4]] == ([0, 0x40, 0x50, 0x80] if c8 == 1 else [0xc0, 0xd0, 0, 0x40, 0x50, 0x80]), [hex(offs8(b)) for b in grp[:n - 4]])
                ok(tag + 'C8 store predicates (form 2: @P0 on 0xC0 and 0xD0 as OptiX, the rest unpredicated)', [pred(b) for b in grp[:n - 4]] == ([(7, 0)] * 4 if c8 == 1 else [(0, 0), (0, 0)] + [(7, 0)] * 4), [pred(b) for b in grp[:n - 4]])
                ok(tag + 'C8 GO unpredicated, load offsets 0x300 0x320 0x3D0 unpredicated, the last closes', pred(grp[n - 4]) == (7, 0) and [offs8(b) for b in grp[n - 3:]] == [0x300, 0x320, 0x3d0] and all(pred(b) == (7, 0) for b in grp[n - 3:]), [hex(offs8(b)) for b in grp[n - 3:]])
                ok(tag + 'C8 TTUOPEN has NO dual bit and is unpredicated', bit(body[gi], 72) == 0 and pred(body[gi]) == (7, 0), bit(body[gi], 72))
            if SM == 75 and not meta.get('remap'):   # A10 SM75: the group is byte for byte the live SM75 IAS group (register fields included)
                d = open(sys.argv[2], 'rb').read(); gd = [d[0xa750 + 16 * k:0xa750 + 16 * k + 16] for k in range(17)]
                ok(tag + 'A10 SM75 group equals the SM75 IAS dump byte for byte (file offset 0xa750, 17 instructions)', body[gi:gi + 17] == gd and n == 15)
            if SM == 75:
                ok(tag + 'A13 SM75 TTUOPEN has the DUAL bit and is unpredicated', bit(body[gi], 72) == 1 and pred(body[gi]) == (7, 0))
            if SM == 120 and len(sys.argv) > 2 and not meta.get('remap'):   # A10 plain SM120: the group is byte for byte the dump's (register fields included)
                d = open(sys.argv[2], 'rb').read(); gd = [d[0x20000 - 0x10120 + 16 * k:0x20000 - 0x10120 + 16 * k + 16] for k in range(19)]
                ok(tag + 'A10 SM120 group equals the SM120 dump byte for byte', body[gi:gi + 19] == gd)
            # A12 (2026-11-10, Cesar): TTUST Rb, Rc and TTULD Rd, Rd2 are even aligned 64 bit register pairs on SM89
            # and SM120 (IDEST_SIZE 64; the spec requires even Rd and Rd2). Each base register must be even or RZ.
            fld = lambda b, lo: (W(b) >> lo) & 0xff
            regs = [(k, fld(b, lo)) for b in grp for k, lo in ((('ST Rb', 32), ('ST Rc', 64)) if low12(b) == ST else (('LD Rd', 16), ('LD Rd2', 64)) if low12(b) == LD else ())]
            odd = [(k, r) for k, r in regs if r != 255 and r % 2]
            ok(tag + 'A12 every TTUST/TTULD register pair base is even (or RZ)', not odd and len(regs) == 2 * sum(1 for b in grp if low12(b) in (ST, LD)), (odd, len(regs)))
            ok(tag + 'A11 no branch or BSSY/BSYNC between OPEN and CLOSE',
               not any(low12(b) in (0x947, 0x945, 0x941, 0x94d, 0x950, 0x943, 0x949) for b in body[gi:gi + 2 + n]))
            total += n + 2
            if si + 1 < len(groups):
                nxt = body[gi + 2 + n]
                ok(tag + 'next instruction after CLOSE waits on every scoreboard (session closed before the next OPEN)',
                   low12(nxt) == 0x918 and ((W(nxt[8:]) >> 52) & 0x3f) == 0x3f)
                ok(tag + 'no TTU instruction between this CLOSE and the next OPEN',
                   not any(low12(b) in TTU for b in body[gi + 2 + n:groups[si + 1]]))
        ok('A6 no other TTU anywhere in the binary', len(hits) == total, (len(hits), total))
        if meta.get('remap') and len(sys.argv) > 2:   # A10 with remap: only register fields may differ
            d = open(sys.argv[2], 'rb').read()
            dump = [d[0xa750 + 16 * k:0xa750 + 16 * k + 16] for k in range(17)] if SM == 75 else [d[0xbb60 + 16 * k:0xbb60 + 16 * k + 16] for k in range(17)] if meta.get('ias') else [d[0x20000 - 0x10120 + 16 * k:0x20000 - 0x10120 + 16 * k + 16] for k in range(19)] if SM == 120 else [d[0x14000 - 0xfb50 + 16 * k:0x14000 - 0xfb50 + 16 * k + 16] for k in range(19)]
            regmask = lambda b: W(b) & ~((0xff << 16) | (0xff << 32) | (0xff << 64)) if low12(b) in (ST, LD) else W(b)
            for gi in groups:
                same = all(regmask(a) == regmask(b) for a, b in zip(body[gi:gi + len(dump)], dump))
                ok('A10 remapped group equals the OptiX group except register fields (session at %d)' % gi, same)
            pm = {int(k): v for k, v in meta['regmap'].items()}
            ok('A10 register map is a pair aligned one to one map', len(set(pm.values())) == len(pm) and all(pm[k] % 2 == k % 2 for k in pm))
            def mapped(b):   # 2026-12-14: the register fields are not free: each must be the dump's register through the map (RZ stays RZ). Before this a wrong store register passed.
                w = W(b)
                for lo in ((32, 64) if low12(b) == ST else (16, 64) if low12(b) == LD else ()):
                    r = (w >> lo) & 0xff
                    if r != 255: w = (w & ~(0xff << lo)) | (pm.get(r, r) << lo)
                return w
            for gi in groups:
                ok('A10 remapped group: every register field is the dump register through the register map (session at %d)' % gi, [W(b) for b in body[gi:gi + len(dump)]] == [mapped(b) for b in dump])
        brs = [i for i, b in enumerate(body[:ex]) if low12(b) in (0x947, 0x949, 0x943)]
        if meta.get('rtnn'):
            pass   # rehosted loop (build_rtnn.py): its shape is checked by the L rules below
        elif meta.get('loop'):   # --loop: exactly one backward BRA, after the group, back to TTUOPEN; never inside a session
            off = lambda b: (W(b) >> 32) & 0xffffffff
            tgt = [i + 1 + (sbo(body[i]) // 16) for i in brs]
            if meta.get('outer'):   # --outer: the inner branch to the TTUOPEN, then one outer backward BRA to the record's pointer set up, after the stores
                oa = meta['outer_at']
                ok('B15 outer: two backward BRAs: to the TTUOPEN (after the CLOSE), then to the record start (after the stores, before EXIT)',
                   len(brs) == 2 and all(low12(body[i]) == 0x947 for i in brs) and tgt == [g, oa] and brs[0] > g + 18 and brs[1] > brs[0] and oa < g, (brs, tgt, g, oa))
            else:
                ok('B15 loop: exactly one branch, a backward BRA to the TTUOPEN, after the CLOSE',
                   len(brs) == 1 and low12(body[brs[0]]) == 0x947 and tgt == [g] and brs[0] > g + 18, (brs, tgt, g))
            ok('B15 loop: no TTU instruction after the branch target other than the one group', len(hits) == 19, len(hits))
        elif meta.get('sibling'):   # q20 --sibling: exactly one branch, an @!P6 backward BRA to the spin load, after the first session's CLOSE and before the second group; no TTU instruction inside the spin
            off = lambda b: (W(b) >> 32) & 0xffffffff
            tgt = [i + 1 + (sbo(body[i]) // 16) for i in brs]
            g1 = groups[0]
            if meta.get('sibccctl'):   # (h): the one extra branch in the main code is the forward @P1 BRA to the B path; the backward spin test below is about the rest
                fw = meta['sibccctl_bra']
                ok('B15 sibccctl: one forward @P1 BRA right after the smfilter EXIT, target = the B path after the main EXIT', fw in brs and pred(body[fw]) == (1, 0) and tgt[brs.index(fw)] == meta['bpath'] and meta['bpath'] > ex + 1, (fw, brs, tgt, meta['bpath'], ex))
                ok('B15 sibccctl: the forward BRA has no sign extension bits (bits 64..81 zero: the offset is positive)', ((W(body[fw]) >> 64) & 0x3ffff) == 0, hex((W(body[fw]) >> 64) & 0x3ffff))
                brs = [i for i in brs if i != fw]; tgt = [t for i, t in zip([i for i in range(len(body[:ex])) if low12(body[i]) in (0x947, 0x949, 0x943)], tgt) if i != fw]
            ok('B15 sibling: exactly one backward BRA (@!P6) between the sessions, to the spin load, no TTU instruction in the loop',
               len(brs) == 1 and low12(body[brs[0]]) == 0x947 and g1 + 18 < tgt[0] < brs[0] < groups[1] and ((W(body[brs[0]]) >> 12) & 0xf) == 0xe
               and low12(body[tgt[0]]) == 0x981 and not any(low12(body[i]) in TTU for i in range(tgt[0], brs[0] + 1)), (brs, tgt, groups))
            FOPS = (0x992, 0x9ab, 0x5ab, 0x98f) if SM == 120 else (0x992, 0x9ab, 0x98f)   # MEMBAR, ERRBAR, [SM120: CGAERRBAR], CCTL: nvcc's fence.acq_rel.gpu (SM120 has the extra CGAERRBAR; 2026-11-19)
            fl = [i for i, b in enumerate(body[:ex]) if low12(b) in FOPS]   # this build's only memory fence opcodes
            if meta.get('ownfence'):
                ok('B15 ownfence: exactly MEMBAR.ALL.GPU, ERRBAR, %sCCTL.IVALL in a row, unpredicated, after the first CLOSE and before the spin, outside every session' % ('CGAERRBAR, ' if SM == 120 else ''),
                   len(fl) == len(FOPS) and all(fl[k + 1] == fl[k] + 1 for k in range(len(fl) - 1)) and g1 + 18 < fl[0] and fl[-1] < tgt[0] and [low12(body[i]) for i in fl] == list(FOPS) and all(pred(body[i]) == (7, 0) for i in fl), (fl, tgt, groups))
            else:
                ok('B15 no fence instruction in the TTU kernel unless --ownfence', not fl, fl)
            if meta.get('ownccctl'):   # q22 (i): exactly one TTUCCTL.IVALL (stage 1; NOP in stage 0) after the first CLOSE, before the spin, outside every session, followed by 4 stall 15 NOPs
                from build_patch import ttuccttl_bytes
                cc = [i for i, b in enumerate(body) if low12(b) == 0x3d5]
                if meta['stage'] == 1:
                    ok('B15 ownccctl: exactly one TTUCCTL.IVALL, ivall bit 80, unpredicated, bytes = encoder output, after the first session and before the spin, before the second TTUOPEN',
                       len(cc) == 1 and bit(body[cc[0]], 80) and pred(body[cc[0]]) == (7, 0) and bytes(body[cc[0]]) == ttuccttl_bytes() and g1 + 18 < cc[0] < tgt[0] and cc[0] < groups[1], (cc, tgt, groups))
                    ok('B15 ownccctl: followed by 4 NOPs with stall 15', all(low12(body[cc[0] + 1 + k]) == 0x918 and ((W(body[cc[0] + 1 + k][8:]) >> 41) & 0xf) == 15 for k in range(4)))
                else:
                    ok('B15 ownccctl: stage 0 has no TTUCCTL', not cc, cc)
            else:
                # --sibccctl (F161): the one TTUCCTL is in the B path (after the main EXIT); the (h) rules below pin it down (exactly one, bytes, position). The main path still may have none.
                lim = meta['bpath'] if meta.get('sibccctl') else len(body)
                ok('B15 no TTUCCTL in the sibling kernel unless --ownccctl (or, with --sibccctl, only in the B path, checked by the (h) rules)', not [i for i, b in enumerate(body[:lim]) if low12(b) == 0x3d5])
        elif meta.get('stream'):   # q32 --stream: exactly one backward @P5 BRA between the sessions (a counted loop of ordinary loads), no TTU instruction inside it
            off = lambda b: (W(b) >> 32) & 0xffffffff
            tgt = [i + 1 + (sbo(body[i]) // 16) for i in brs]
            g1 = groups[0]
            ok('B15 stream: exactly one backward BRA (@P5) after the first session and before the second, no TTU instruction in the loop',
               len(brs) == 1 and low12(body[brs[0]]) == 0x947 and pred(body[brs[0]]) == (5, 0) and g1 + 18 < tgt[0] < brs[0] < groups[1] and not any(low12(body[i]) in TTU for i in range(tgt[0], brs[0] + 1)), (brs, tgt, groups))
        elif meta.get('delay'):   # q32 --delay: exactly one backward @P5 BRA between the sessions (a counted ALU loop), no TTU instruction and no memory instruction inside it
            off = lambda b: (W(b) >> 32) & 0xffffffff
            tgt = [i + 1 + (sbo(body[i]) // 16) for i in brs]
            g1 = groups[0]
            ok('B15 delay: exactly one backward BRA (@P5) after the first session and before the second, loop body = IADD3, LOP3, BRA only',
               len(brs) == 1 and low12(body[brs[0]]) == 0x947 and pred(body[brs[0]]) == (5, 0) and g1 + 18 < tgt[0] < brs[0] < groups[1] and brs[0] - tgt[0] == 2
               and [low12(body[i]) for i in range(tgt[0], brs[0])] == [0x810, 0x212], (brs, tgt, groups, [hex(low12(body[i])) for i in range(max(0, brs[0] - 3), brs[0] + 1)]))
        elif meta.get('aluwarps'):   # Sched_2: one forward @P2 BRA to the ALU path; the ALU path is plain ALU code with its own barrier, no TTU
            fw, ap = meta['abra'], meta['apath']; offf = (W(body[fw]) >> 32) & 0xffffffff
            ok('B15 aluwarps: exactly one branch before the main EXIT: a forward @P2 BRA to the ALU path right after the main EXIT and BRA self, positive offset (bits 64..81 zero), before any TTU instruction and any barrier',
               brs == [fw] and low12(body[fw]) == 0x947 and pred(body[fw]) == (2, 0) and fw + 1 + offf // 16 == ap and ap == ex + 2 and ((W(body[fw]) >> 64) & 0x3ffff) == 0
               and all(low12(b) not in TTU and low12(b) != 0xb1d for b in body[:fw + 1]), (brs, fw, ap, ex))
            alast = next(i for i in range(ap, len(body)) if low12(body[i]) == 0x94d and pred(body[i]) == (7, 0)); apt = body[ap:alast + 2]
            ok('B15 aluwarps: ALU path ends with EXIT and BRA self, then only NOP padding', low12(body[alast + 1]) == 0x947 and all(low12(b) == 0x918 for b in body[alast + 2:]), alast)
            ok('B15 aluwarps: no TTU instruction, no load, no atomic, no second EXIT in the ALU path', not [b for b in apt if low12(b) in TTU | {0x981, 0x98e, 0x9a8}] and len([b for b in apt if low12(b) == 0x94d]) == 1)
            bars_ = [b for b in apt if low12(b) == 0xb1d]
            ok('B15 aluwarps: exactly one BAR.SYNC 0, blocking form, in the ALU path (the main path has the other one)', len(bars_) == 1 and ((W(bars_[0]) >> 80) & 1) == 0 and ((W(bars_[0]) >> 77) & 7) == 0)
            abr = [i for i, b in enumerate(apt) if low12(b) == 0x947 and i != len(apt) - 1]
            offp = lambda b: (W(b) >> 32) & 0xffffffff
            tg = [i + 1 + ((offp(apt[i]) - (1 << 32 if offp(apt[i]) >> 31 else 0)) // 16) for i in abr]
            nd = 1 if meta.get('aludelay') else 0
            if nd:
                ok('B15 aluwarps: the delay loop: a backward @P4 BRA over IADD3, LOP3 only, before the clock read and the FFMA loop', len(abr) == 2 and pred(apt[abr[0]]) == (4, 0) and 0 < tg[0] < abr[0] and all(low12(apt[i]) in (0x810, 0x212) for i in range(tg[0], abr[0])), (abr, tg))
            ok('B15 aluwarps: exactly one FFMA loop branch, a backward @P5 BRA over FFMA, IADD3, LOP3 only (a counted loop)', len(abr) == 1 + nd and pred(apt[abr[-1]]) == (5, 0) and 0 < tg[-1] < abr[-1] and all(low12(apt[i]) in (0x223, 0x810, 0x212) for i in range(tg[-1], abr[-1])), (abr, tg))
            ff = [b for b in apt if low12(b) == 0x223]
            ok('B15 aluwarps: aluunroll (12 by default) FFMA, all unpredicated, Rd = Ra in R8..R15, Rb = R17 for even Ra and R16 for odd Ra, Rc = RZ (independent accumulators, no bank conflict)', len(ff) == meta.get('aluunroll', 12) and meta.get('aluunroll', 12) % 8 == 0 and all(pred(b) == (7, 0) and (W(b) >> 16) & 0xff == (W(b) >> 24) & 0xff and 8 <= (W(b) >> 16) & 0xff <= 15 and (W(b) >> 32) & 0xff == (17 if (W(b) >> 24) & 1 == 0 else 16) and (W(b) >> 64) & 0xff == 255 for b in ff), len(ff))
            sts = [b for b in apt if low12(b) == 0x986]
            ok('B15 aluwarps: exactly four stores, the clock registers to the record slots of the main path (slots 84 to 87)', sorted((W(b) >> 40) & 0xffffff for b in sts) == [4 * k for k in (84, 85, 86, 87)], [(W(b) >> 40) & 0xffffff for b in sts])
        else:
            ok('B15 no branch anywhere before EXIT', not brs)
    if meta.get('cctl'):   # Interface_7: exactly one TTUCCTL.IVALL in stage 1 (none in stage 0), unpredicated, right after the first session's wait NOP, outside every session, followed by 4 stall 15 NOPs
        cc = [i for i, b in enumerate(body) if low12(b) == 0x3d5]
        g0 = groups[0]; GLc = meta.get('group_len', 19)
        if meta['stage'] == 1:
            ok('cctl: exactly one TTUCCTL, ivall bit 80 set, unpredicated', len(cc) == 1 and (variant or (bit(body[cc[0]], 80) and pred(body[cc[0]]) == (7, 0))), cc)
            if meta.get('l1t'):   # --l1t: only ordinary loads (LDG 0x981) and NOPs between the first session's wait NOP and the TTUCCTL
                ok('cctl (l1t): after the first session and its wait NOP, only LDG and NOP before it, before the second TTUOPEN', len(cc) == 1 and g0 + GLc + 1 <= cc[0] < groups[1] and all(low12(body[k]) in (0x981, 0x918) for k in range(g0 + GLc + 1, cc[0])), (cc, groups))
            else:
                ok('cctl: right after the first session and its wait NOP, before the second TTUOPEN', cc == [g0 + GLc + 1] and cc[0] < groups[1], (cc, groups))
            from build_patch import ttuccttl_bytes
            ok('cctl: bytes equal the EoSS encoder output for TTUCCTL.IVALL' + (' (variant %s: with its one field changed)' % variant if variant else ''), bytes(body[cc[0]]) == (cctl_variant_bytes(variant, ttuccttl_bytes()) if variant else ttuccttl_bytes()))
            ok('cctl: followed by 4 NOPs with stall 15', all(low12(body[cc[0] + 1 + k]) == 0x918 and ((W(body[cc[0] + 1 + k][8:]) >> 41) & 0xf) == 15 for k in range(4)))
        else:
            ok('cctl: stage 0 has no TTUCCTL', not cc, cc)
    if meta.get('sibccctl'):   # q22 (h): the B path (after the main EXIT and BRA self): no session, no OPEN/FUSE/ST/GO/LD, exactly one TTUCCTL.IVALL (stage 1; NOP in stage 0), after its spin on flag1, never predicated
        bp = meta['bpath']; last = max(i for i in range(bp, len(body)) if low12(body[i]) == 0x947); tail = body[bp:last + 1]   # the section after the B path is NOP padding
        cc = [bp + i for i, b in enumerate(tail) if low12(b) == 0x3d5]
        ok('(h) B path starts after the main EXIT and BRA self, ends with EXIT and BRA self', bp == ex + 2 and low12(body[last - 1]) == 0x94d and pred(body[last - 1]) == (7, 0) and all(low12(b) == 0x918 for b in body[last + 1:]), (bp, ex, last))
        ok('(h) B path has no TTUOPEN, TTUMACROFUSE, TTUST, TTUGO or TTULD', not [b for b in tail if low12(b) in TTU])
        ok('(h) B path in the whole binary: exactly one TTUCCTL.IVALL in stage 1, none in stage 0, unpredicated, ivall bit 80', (len(cc) == 1 and bit(body[cc[0]], 80) and pred(body[cc[0]]) == (7, 0)) if meta['stage'] == 1 else not cc, cc)
        if meta['stage'] == 1:
            from build_patch import ttuccttl_bytes
            ok('(h) TTUCCTL bytes equal the EoSS encoder output', bytes(body[cc[0]]) == ttuccttl_bytes())
            ok('(h) no TTUCCTL anywhere else in the kernel', len([1 for b in body if low12(b) == 0x3d5]) == 1)
            bra = [i for i in range(bp, last) if low12(body[i]) == 0x947]
            ok('(h) TTUCCTL comes after the one backward spin BRA (flag1) and is followed by 4 stall 15 NOPs', len(bra) == 1 and bra[0] < cc[0] and all(low12(body[cc[0] + 1 + k]) == 0x918 and ((W(body[cc[0] + 1 + k][8:]) >> 41) & 0xf) == 15 for k in range(4)), (bra, cc))
        stg_ = [bp + i for i, b in enumerate(tail) if low12(b) == 0x986]
        ok('(h) B path stores exactly once (flag2 at +128)', len(stg_) == 1 and ((W(body[stg_[0]]) >> 40) & 0xffffff) == 128, stg_)
    wt = lambda b: (W(b[8:]) >> 52) & 0x3f
    stall = lambda b: (W(b[8:]) >> 41) & 0xf
    nb = meta.get('barnops', 1) if meta.get('sync') else 0
    CLK = meta.get('clock') and not meta.get('l1t')   # --l1t: the clock window is the timed reload between the sessions, not the group
    LCK = bool(meta.get('lclock'))   # HG_1 --lclock: start clock right before TTUOPEN (as --clock), end clock after the resume loop
    c = (1 if (CLK or LCK) else 0) + ((1 + nb) if meta.get('sync') else 0) + (1 if meta.get('preclk') else 0) + (1 if meta.get('gtime') else 0) + (1 if meta.get('sr133') else 0) + (1 if meta.get('sleepb') else 0)
    GL = meta.get('group_len', 19)
    NA = meta.get('alu', 0)
    if NA:   # Throughput_4: exactly NA IADD3 right after the group, none of them TTU, then the wait NOP
        ok('alu: %d IADD3 right after the group, before the wait NOP' % NA,
           all(low12(body[g + GL + k]) == 0x810 for k in range(NA)) and low12(body[g + GL + NA]) == 0x918)
    GL += NA
    if meta.get('sleepb'):   # @P1 NANOSLEEP right after the P0 stall NOP, before any clock read and the group
        ns = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x95d]
        ok('sleepb: one @P1 NANOSLEEP, before the group', len(ns) == 1 and ns[0] < g and pred(body[ns[0]]) == (1, 0), ns)
    is_clk = lambda b, rd: low12(b) == 0x805 and (W(b) >> 16) & 0xff == rd and (W(b) >> 72) & 0xff == 0x50
    cs, ce = meta.get('clk', [84, 86])
    f4 = 4 if meta.get('smfilter') and not meta.get('twice') else 0   # S2R, 2 ISETP, @P0 EXIT sit between the wait and ISETP P0
    ok('B12 loads waited on before ISETP P0 (and before the SM filter)', low12(body[g - 3 - c - f4]) == 0x918 and wt(body[g - 3 - c - f4]) == 0x3f)
    ok('B12 ISETP P0 then a NOP with stall 15 before the group',
       low12(body[g - 2 - c]) == 0x80c and low12(body[g - 1 - c]) == 0x918 and stall(body[g - 1 - c]) == 15)
    ok('B13 NOP after the group waits on all scoreboards', low12(body[g + GL]) == 0x918 and wt(body[g + GL]) == 0x3f)
    if meta.get('emit'):   # E5: the ISETP that makes P0 true is the encoder's (stage 0 builds carry it too)
        from ttu.rehost import emit_group as EG
        ok('E5 the ISETP before the group equals emit_group.isetp_p0_true(R90) from the encoder', bytes(body[g - 2 - c]) == EG.isetp_p0_true(ra=90))
        ok('E5 layout records emit and no dump key', 'dump' not in meta, sorted(k for k in meta if 'dump' in k))
    if meta.get('l1t'):
        cl = [i for i, b in enumerate(body) if is_clk(b, cs) or is_clk(b, ce)]
        ok('l1t: exactly two CS2R SR_CLOCKLO (start, end), both between the sessions, no TTU instruction between them', len(cl) == 2 and groups[0] + GL < cl[0] < cl[1] < groups[1] and not [i for i in range(cl[0], cl[1]) if low12(body[i]) in TTU], cl)
    if LCK:
        cl = [i for i, b in enumerate(body[:ex]) if is_clk(b, cs) or is_clk(b, ce)]
        loop_bra = [i for i in range(g + GL, ex) if low12(body[i]) == 0x947]
        ok('lclock: exactly two CS2R SR_CLOCKLO, the first right before TTUOPEN, the second after the resume loop branch, no TTU instruction after the second',
           len(cl) == 2 and cl[0] == g - 1 and is_clk(body[g - 1], cs) and len(loop_bra) == 1 and cl[1] > loop_bra[0] and not [i for i in range(cl[1], ex) if low12(body[i]) in TTU], (cl, loop_bra))
    if CLK:
        ok('clock: CS2R SR_CLOCKLO right before TTUOPEN', is_clk(body[g - 1], cs), cs)
        ok('clock: CS2R SR_CLOCKLO right after the wait NOP', is_clk(body[g + GL + 1], ce), ce)
    if meta.get('sr133'):   # S2R SR_TTU_TICKET_INFO (0x85): one before the start clock, one after the end clock, both outside the group
        s2r = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x919 and ((W(b) >> 72) & 0xff) == 0x85]
        ok('sr133: two S2R SR133, one before TTUOPEN and one after the group', len(s2r) == 2 and s2r[0] < g and s2r[1] > g + GL, s2r)
    pexits = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x94d]
    if meta.get('smfilter'):
        first_ttu = min([i for i, b in enumerate(body) if low12(b) in TTU] or [ex])
        bars = [i for i, b in enumerate(body) if low12(b) == 0xb1d]
        ok('smfilter: one predicated EXIT, before any TTU instruction and any barrier',
           len(pexits) == 1 and pexits[0] < first_ttu and all(pexits[0] < x for x in bars) and pred(body[pexits[0]]) != (7, 0), pexits)
        ok('smfilter: it is preceded by S2R SR_VIRTUALSMID and two compares',
           low12(body[pexits[0] - 3]) == 0x919 and ((W(body[pexits[0] - 3]) >> 72) & 0xff) == 0x43
           and low12(body[pexits[0] - 2]) == 0x20c and low12(body[pexits[0] - 1]) == 0x20c)
    else:
        ok('no early EXIT' + (' (the lane mask build has exactly one, rule M1)' if meta.get('lane0') else ''), (len(pexits) == 1) if meta.get('lane0') else not pexits, pexits)
    if meta.get('gtime'):
        gt = lambda b, rd: low12(b) == 0x805 and (W(b) >> 16) & 0xff == rd and (W(b) >> 72) & 0xff == 0x52
        k = 1 if meta.get('clock') else 0
        g0r, g1r = meta.get('gt', [22, 24])
        ok('gtime: global timer reads around the clock reads', gt(body[g - 1 - k], g0r) and gt(body[g + meta.get('group_len', 19) + 1 + k], g1r), (g0r, g1r))   # group_len: 19 for the GAS group (unchanged: g + 20), 17 for the IAS group
    if meta.get('sync'):
        k = (1 if meta.get('clock') else 0) + (1 if meta.get('gtime') else 0)
        b = body[g - 1 - k - nb]
        ok('sync: NOPs between BAR.SYNC and the clock read / group', all(low12(body[g - 1 - k - i]) == 0x918 for i in range(nb)))
        ok('sync: blocking BAR.SYNC 0 (bit 80 clear) before the clock read / group',
           low12(b) == 0xb1d and ((W(b) >> 80) & 1) == 0 and ((W(b) >> 77) & 7) == 0)
    if meta.get('rtnn'):   # rehosted RTNN style loop (Jack 2026-11-24, R3 to R5): L rules, both stages; the group and ISETP rules E1 to E5 apply as for every emit build
        fb = lambda b, lo: (W(b) >> lo) & 0xff
        brs_l = [i for i, b in enumerate(body[:ex]) if low12(b) in (0x947, 0x949, 0x943)]
        top, lb = meta['loop_top'], meta['loop_bra']
        inr = meta.get('inner')   # (inner_top, inner_bra, bssy, bsync): the count loop of the inline test (F451)
        wp = meta.get('warp')
        wp or ok('L1 exactly one branch before EXIT: a backward @P4 BRA after the group to the NOP with stall 15 right before TTUOPEN, which is also B12 s NOP; with an inner count loop exactly one more backward @P3 BRA to the loop top, inside the post session code',
           brs_l == ([inr[1], lb] if inr else [lb]) and (not inr or (low12(body[inr[1]]) == 0x947 and pred(body[inr[1]]) == (3, 0) and g + GL <= inr[0] < inr[1] < lb and inr[1] + 1 + sbo(body[inr[1]]) // 16 == inr[0])) and low12(body[lb]) == 0x947 and pred(body[lb]) == (4, 0) and lb > g + GL and lb + 1 + sbo(body[lb]) // 16 == top == g - 1 and low12(body[top]) == 0x918 and stall(body[top]) == 15, (brs_l, lb, top, g))
        pex = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x94d]
        wp or ok('L2 no BSSY, BSYNC, barrier, atomic or call before the final EXIT; no other EXIT unless the lane mask build has its one', not any(low12(b) in (0xb1d, 0x98e, 0x9a8, 0x943) for b in body[:ex]) and (len(pex) == (1 if meta.get('lane0') else 0)), pex)
        bs = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x945]; by = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x941]
        wp or ok('L2b convergence barrier: none, or (with the inner count loop) exactly one BSSY before the loop top and one BSYNC right after the inner branch, the BSSY target being the instruction after the BSYNC, all after the CLOSE and before the outer branch',
           (not inr and not bs and not by) or (inr is not None and len(bs) == 1 and len(by) == 1 and bs[0] == inr[2] and by[0] == inr[3] and g + GL <= bs[0] < inr[0] and by[0] == inr[1] + 1 and bs[0] + 1 + sbo(body[bs[0]]) // 16 == by[0] + 1 and by[0] < lb), (bs, by))
        if meta.get('lane0'):   # M1 (Jack 2026-11-24): only lane 0 of the warp runs: S2R SR_TID.X, then ISETP.NE P1 = (tid != 0), then @P1 EXIT, all before any load and any TTU instruction
            pi = pex[0] if pex else -1; first_ttu = min([i for i, b in enumerate(body) if low12(b) in TTU] or [ex]); first_ld = min([i for i, b in enumerate(body) if low12(b) == 0x981] or [ex])
            s2r_i = pi - 3   # the four instructions right before the exit: S2R SR_TID.X, NOP (wait all), ISETP.NE P1, Rtid, RZ, @P1 EXIT (the nvcc prologue has its own S2R SR_TID.X earlier)
            ok('M1 lane mask: S2R SR_TID.X, a NOP waiting on all scoreboards, ISETP.NE P1, Rtid, RZ (the S2R register), then @P1 EXIT, all before the first load and the first TTU instruction',
               len(pex) == 1 and pred(body[pi]) == (1, 0) and s2r_i > 0 and low12(body[s2r_i]) == 0x919 and ((W(body[s2r_i]) >> 72) & 0xff) == 0x21 and low12(body[pi - 1]) == 0x20c and fb(body[pi - 1], 24) == fb(body[s2r_i], 16)
               and fb(body[pi - 1], 32) == 255 and ((W(body[pi - 1]) >> 81) & 7) == 1 and ((W(body[pi - 1]) >> 24) & 0xff) != 255 and low12(body[s2r_i + 1]) == 0x918 and ((W(body[s2r_i + 1][8:]) >> 52) & 0x3f) == 0x3f
               and pi < first_ld and pi < first_ttu, (pex, s2r_i))
        rd_ = lambda b: fb(b, 16)
        init = [i for i, b in enumerate(body[:g]) if low12(b) == 0x810 and rd_(b) == 118 and fb(b, 24) == 255]
        dec_ = [i for i in range(g + GL, lb) if low12(body[i]) == 0x810 and rd_(body[i]) == 118 and fb(body[i], 24) == 118 and (W(body[i]) >> 32) & 0xffffffff == 0xffffffff]
        cmp_ = [i for i in range(g + GL, lb) if low12(body[i]) == 0x20c and fb(body[i], 24) == 118 and fb(body[i], 32) == 255 and ((W(body[i]) >> 87) & 7) == 2 and ((W(body[i]) >> 81) & 7) == 4]
        rounds = (W(body[init[0]]) >> 32) & 0xffffffff if init else 0
        ok('L3 bounded loop: R118 starts at the recorded rounds (1..400000), is decremented once per round and P4 = (R118 != 0 and P2 = pending) is computed before the branch',
           len(init) == 1 and rounds == meta['rounds'] and 1 <= rounds <= 400000 and len(dec_) == 1 and len(cmp_) == 1 and dec_[0] < cmp_[0] < lb, (init, rounds, dec_, cmp_))
        stgs = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x986]
        nb = [i for i in stgs if fb(body[i], 24) == 116]
        tr = [i for i in stgs if fb(body[i], 24) == 18]   # --trace: the answer registers of every session, unpredicated, through R18 (the lane's trace offset), 22 words at offsets 0 .. 84, before the loop's test
        ntr = 22 if meta.get('trace') else 0
        quad = bool(meta.get('quad'))
        QA, QD, QPR = (40, 42, 64, 66), (75, 79, 87, 107), (1, 2, 5, 6)   # --quad: address pair, data register (the primitive id of candidate k) and predicate of neighbour store k
        W_ = meta.get('width', 4) if quad else 4   # --width (2026-12-05): 2 = the first two of these; 8 = these and four more pairs and data registers, with the same predicates again
        assert W_ in (2, 4, 8)
        if W_ == 2: QA, QD, QPR = QA[:2], QD[:2], QPR[:2]
        if W_ == 8: QA, QD, QPR = QA + (144, 146, 148, 150), QD + (131, 135, 139, 143), QPR + QPR
        qs = [i for i in stgs if quad and fb(body[i], 24) in QA]
        if quad:   # L4q (2026-12-04, step 2 of results_occ.md): four neighbour stores per inner iteration instead of one
            regs4 = tuple(r for a in QA for r in (a, a + 1))
            wr = [i for i, b in enumerate(body[:ex]) if low12(b) not in (0x986, 0x918, 0x947, 0x945, 0x941, 0x94d) and rd_(b) in regs4 and low12(b) not in TTU]
            from ttu.rehost import asm as AS
            same = lambda b, c: (W(b) & ((1 << 105) - 1)) == (W(c) & ((1 << 105) - 1))   # everything but the control word
            lo_w = [i for i in wr if rd_(body[i]) in QA]; hi_w = [i for i in wr if rd_(body[i]) - 1 in QA]
            meta.get('dec') or ok('L4q quad: exactly width (4, 2 or 8) neighbour stores inside the inner loop, store k through address pair QA[k], data QD[k], predicated @QPR[k], offset 0',
               meta['inline'] == 'full' and inr is not None and len(qs) == W_ and [fb(body[i], 24) for i in qs] == list(QA) and [fb(body[i], 32) for i in qs] == list(QD)
               and [pred(body[i]) for i in qs] == [(p, 0) for p in QPR] and all(((W(body[i]) >> 40) & 0xffffff) == 0 and inr[0] <= i < inr[1] for i in qs), (qs, [fb(body[i], 24) for i in qs]))
            meta.get('dec') or ok('L4q quad: each address pair is written only by MOV low, R116 (inside the inner loop, before its store) and MOV high, R117 (before the loop)',
               len(qs) == W_ and [fb(body[i], 24) for i in qs] == list(QA) and len(lo_w) == W_ and len(hi_w) == W_ and len(wr) == 2 * W_ and all(same(body[i], AS.mov(rd_(body[i]), 116)) and inr[0] <= i < qs[QA.index(rd_(body[i]))] for i in lo_w)
               and all(same(body[i], AS.mov(rd_(body[i]), 117)) and i < top for i in hi_w), (lo_w, hi_w, wr))
        ok('L4 stores: all through the out pointer R4 at slots 0..95, except the neighbour stores (one, [R116], predicated @P6, offset 0, in a full inline test; none through R116 in a quad build, see L4q) and, in a trace build only, 22 unpredicated stores [R18 + 4k] k < 22 inside the loop',
           all(fb(body[i], 24) in (4, 116, 18) + (QA if quad else ()) for i in stgs) and len(nb) == (1 if meta['inline'] == 'full' and not quad and not meta.get('knn') else 0) and all(pred(body[i]) == (6, 0) and (W(body[i]) >> 40) & 0xffffff == 0 for i in nb)
           and len(tr) == ntr and all(pred(body[i]) == (7, 0) and g + GL <= i < lb and ((W(body[i]) >> 40) & 0xffffff) == 4 * k for k, i in enumerate(tr))
           and all(((W(body[i]) >> 40) & 0xffffff) % 4 == 0 and ((W(body[i]) >> 40) & 0xffffff) < 4 * 96 for i in stgs if i not in nb and i not in tr), (len(stgs), len(nb), len(tr)))
        ldgs = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x981]
        if quad and meta.get('width', 4) != 4:   # L5w (2026-12-05): exactly width point loads through R100 at offsets 16k, in table order, into their quads, predicated @P4, inside the inner loop
            wl = [i for i in ldgs if fb(body[i], 24) == 100]; dst = ((72, 76, 84, 104) + (128, 132, 136, 140))[:meta['width']]
            ok('L5w width: the point loads (offsets 16k into their quads, @P4, inner loop); no traversal unit instruction names any of these registers or the store addresses',
               [((W(body[i]) >> 40) & 0xffffff, fb(body[i], 16), pred(body[i])) for i in wl] == [(16 * k, d, (4, 0)) for k, d in enumerate(dst)] and all(inr[0] <= i < inr[1] for i in wl)
               and not any(((W(b) >> lo) & 0xff) in set(r + j for r in dst for j in range(4)) | set(range(144, 152)) for b in body if low12(b) in TTU for lo in ((32, 64) if low12(b) == ST else (16, 64) if low12(b) == LD else ())), wl)
        k4 = bool(meta.get('knn4'))
        pl = [i for i in ldgs if fb(body[i], 24) in (96, 100)]
        wp or ok('L5 loads: through the in pointer R92 or, in the inline test only, the record pointer R96 and the point pointer R100 (predicated @P4; a knn4 build: exactly four loads through R100, offsets 0 16 32 48 into R72 R76 R84 R104, predicated @P1 @P2 @P5 @P6, inside the inner loop)',
           all(fb(body[i], 24) in (92, 96, 100) for i in ldgs) and (all(pred(body[i]) == (4, 0) for i in pl) if not k4 else
           [(fb(body[i], 24), (W(body[i]) >> 40) & 0xffffff, fb(body[i], 16), pred(body[i])) for i in pl] == [(100, 16 * k, d, (p, 0)) for k, (d, p) in enumerate(zip((72, 76, 84, 104), (1, 2, 5, 6)))]
           and all(inr[0] <= i < inr[1] for i in pl)), sorted(set(fb(body[i], 24) for i in ldgs)))
        ok('L6 the loop body between the CLOSE and the branch has no TTU instruction and no backward branch; exactly one session in the binary',
           not any(low12(b) in TTU for b in body[g + 19:ex]) and (meta['stage'] == 0 or len([1 for b in body if low12(b) in TTU]) == 19), '')
    if meta.get('rtnn') and meta.get('warp'):   # W rules (2026-12-09, Warp_1): persistent warps that take chunks of 32 queries from an atomic counter around the session loop
        from ttu.rehost import asm as AS
        wp = meta['warp']; fb = lambda b, lo: (W(b) >> lo) & 0xff; imm32 = lambda b: (W(b) >> 32) & 0xffffffff
        same = lambda b, c: (W(b) & ((1 << 105) - 1)) == (W(c) & ((1 << 105) - 1))   # everything but the control word
        waits = lambda i: low12(body[i]) == 0x918 and wt(body[i]) == 0x3f
        top, lb, ct = meta['loop_top'], meta['loop_bra'], wp['chunk_top']; inr = meta.get('inner')
        brs = [i for i, b in enumerate(body[:ex]) if low12(b) in (0x947, 0x949, 0x943)]
        tg = lambda i: i + 1 + sbo(body[i]) // 16
        meta.get('dec') or ok('W1 exactly five branches before EXIT, in this order: two forward @P1 to the EXIT, the inner @P3 to its loop top, the session @P4 to the stall 15 NOP before TTUOPEN, one unconditional back to the chunk top (a NOP waiting on all) right before the EXIT',
           inr is not None and len(brs) == 5 and all(low12(body[i]) == 0x947 for i in brs) and [pred(body[i]) for i in brs] == [(1, 0), (1, 0), (3, 0), (4, 0), (7, 0)]
           and brs[0] < brs[1] < g < brs[2] < brs[3] < brs[4] == ex - 1 and tg(brs[0]) == ex and tg(brs[1]) == ex and brs[2] == inr[1] and tg(brs[2]) == inr[0] and brs[3] == lb and tg(lb) == top == g - 1 and stall(body[top]) == 15
           and tg(brs[4]) == ct and ct < brs[0] and waits(ct) and waits(brs[4] - 1), (brs, [tg(i) for i in brs]))
        bs = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x945]; by = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x941]
        meta.get('dec') or ok('W2 two convergence barriers: B1 from before the session loop (set after the chunk exits) to the instruction right after the session branch, B0 around the inner loop; no BAR.SYNC, no call',
           len(bs) == 2 and len(by) == 2 and inr is not None and bs == [wp['bssy1'], inr[2]] and by == [inr[3], wp['bsync1']] and fb(body[bs[0]], 16) & 15 == 1 and fb(body[by[1]], 16) & 15 == 1 and fb(body[bs[1]], 16) & 15 == 0 and fb(body[by[0]], 16) & 15 == 0
           and brs[1] < bs[0] < top and by[1] == lb + 1 and tg(bs[0]) == by[1] + 1 and tg(bs[1]) == by[0] + 1 and g + 19 <= bs[1] < inr[0] and by[0] == inr[1] + 1
           and not any(low12(b) in (0xb1d, 0x943) for b in body), (bs, by))
        at = [i for i, b in enumerate(body) if low12(b) in (0x98a, 0x98c, 0x98e, 0x98d, 0x98f, 0x9a8, 0x9a9, 0x9aa, 0x38c, 0x38d, 0x3a8) and not (meta.get('pf') and low12(b) == 0x98f) and not (meta.get('dec') and low12(b) == 0x38c)]
        sh_ = [i for i, b in enumerate(body) if low12(b) == 0x589]
        sw = [i for i, b in enumerate(body[:ex]) if low12(b) not in (0x986, 0x918, 0x947, 0x945, 0x941, 0x94d) and low12(b) not in TTU and fb(b, 16) == 11]
        a_ = at[0] if at else 0
        ok('W3 one atomic: ATOMG.E.ADD, @P1, [R18] += R96, after ISETP P1 = (R11 == 0) and R96 = 1, both with stall >= 4 before their wait (a shorter stall let the wait pass early); one SHFL (lane 0 to all, same register); R11 = R0 & 31 is written once, before the chunk top',
           len(at) == 1 and low12(body[a_]) == 0x9a8 and ct < a_ < brs[0] and pred(body[a_]) == (1, 0) and fb(body[a_], 24) == 18 and fb(body[a_], 32) == 96 and fb(body[a_], 16) == 97
           and same(body[a_ - 2], AS.isetp_imm(1, 'EQ', 11, 0)) and same(body[a_ - 1], AS.iadd3_imm(96, AS.RZ, 1))
           and len(sh_) == 1 and a_ < sh_[0] < brs[0] and fb(body[sh_[0]], 16) == 97 and fb(body[sh_[0]], 24) == 97 and fb(body[sh_[0]], 32) == 255 and waits(a_ + 1) and waits(sh_[0] + 1) and stall(body[a_]) >= 4 and stall(body[sh_[0]]) >= 4
           and len(sw) == 1 and sw[0] < ct and same(body[sw[0]], AS.lop3_imm(11, 0, 0x1f, AS.RZ, 0xC0)), (at, sh_, sw))
        r18 = [i for i, b in enumerate(body[:ex]) if low12(b) not in (0x986, 0x918, 0x947, 0x945, 0x941, 0x94d, 0x9a8) and low12(b) not in TTU and fb(b, 16) in (18, 19)]
        ok('W4 the chunk number is bounded: ISETP.GE P1 R97, R98 (R98 = [R18 + 4], waited) then exit, ISETP.GE P1 R97, imm <= 2^20 then exit; R18 R19 are written only by two loads before the chunk top',
           same(body[brs[0] - 1], AS.isetp_reg(1, 'GE', 97, 98)) and low12(body[brs[1] - 1]) in (0x80c, 0x40c) and fb(body[brs[1] - 1], 24) == 97 and 0 < imm32(body[brs[1] - 1]) <= 1 << 20
           and same(body[brs[1] - 1], AS.isetp_imm(1, 'GE', 97, imm32(body[brs[1] - 1]))) and brs[1] == brs[0] + 2
           and low12(body[brs[0] - 3]) == 0x981 and fb(body[brs[0] - 3], 16) == 98 and fb(body[brs[0] - 3], 24) == 18 and ((W(body[brs[0] - 3]) >> 40) & 0xffffff) == 4 and waits(brs[0] - 2)
           and len(r18) == 2 and all(i < ct and low12(body[i]) == 0x981 for i in r18), (r18,))
        wides = [i for i in range(ct, top) if low12(body[i]) in (0x625, 0x825)]
        w5 = lambda i: low12(body[i]) not in (0x986, 0x918, 0x947, 0x945, 0x941, 0x94d, 0x20c, 0x80c) and (fb(body[i], 16) == 5 or (low12(body[i]) in (0x625, 0x825) and fb(body[i], 16) == 4))
        def r5_is_4(i):   # the last write of R5 before wide i, inside this pass of the chunk loop, is R5 = 4
            prev = [j for j in range(ct, i) if w5(j)]
            return bool(prev) and same(body[prev[-1]], AS.iadd3_imm(5, AS.RZ, 4))
        ok('W5 the two address IMAD.WIDE of a chunk each see their multiplier R5 = 4 written in the same pass (R5 is also the high word of the out pointer, which the second one writes)',
           len(wides) == 2 and all(r5_is_4(i) for i in wides) and [fb(body[i], 16) for i in wides] == [94, 4], (wides, [fb(body[i], 16) for i in wides]))
        ldgs = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x981]
        off = lambda i: (W(body[i]) >> 40) & 0xffffff
        meta.get('dec') or ok('W6 loads: constants through R92 (offsets < 384), the lane record through R94 (384..431), the chunk count and the counter address, and in the inline test only R96 / R100 (@P4)',
           all((fb(body[i], 24) == 92 and off(i) < 384) or (fb(body[i], 24) == 94 and 384 <= off(i) < 432) or (fb(body[i], 24) == 18 and off(i) == 4 and fb(body[i], 16) == 98)
               or (fb(body[i], 24) in (96, 100) and pred(body[i]) == (4, 0) and inr[0] <= i < inr[1]) for i in ldgs), sorted(set((fb(body[i], 24), off(i)) for i in ldgs)))
    if meta.get('rtnn') and meta.get('pf'):   # P rules (2026-12-09, Warp_1 b): one L1 prefetch per session of a pending BVH node, inside our own GAS
        from ttu.rehost import asm as AS
        fb = lambda b, lo: (W(b) >> lo) & 0xff
        same = lambda b, c: (W(b) & ((1 << 105) - 1)) == (W(c) & ((1 << 105) - 1))
        pa, pn, inr = meta['pf']['at'], meta['pf']['n'], meta.get('inner')
        blk = range(pa, pa + pn)
        cc = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x98f]
        c_ = cc[0] if cc else 0
        ok('P1 exactly one CCTL.E.PF1 [R112], @P5, in the prefetch block between the traversal group and the inner loop; the block has no branch, load or store',
           len(cc) == 1 and c_ == pa + pn - 1 and g + GL < pa and (pa + pn <= meta['dec']['append'] if meta.get('dec') else inr is not None and pa + pn < inr[0]) and pred(body[c_]) == (5, 0)
           and same(body[c_], AS._b('cctl__sImmOffset', {'e': 1, 'mode': 0, 'op': 0, 'Ra': 'R112', 'Ra_offset': 0}, pg=(5, 0)))
           and not any(low12(body[i]) in (0x947, 0x949, 0x943, 0x981, 0x986) for i in blk), (cc, pa, pn))
        p5 = [i for i in blk if low12(body[i]) in (0x20c, 0x80c) and ((W(body[i]) >> 81) & 7) == 5]
        ok('P2 range check: the last two writers of P5 before the prefetch are ISETP.GE P5 R114, 0 AND P5 and ISETP.LT P5 R114, R123 AND P5, R114 = R115 - R99 just before them, and an ISETP.EQ P5 R119, R122 AND P5 before that',
           len(p5) >= 4 and same(body[p5[-1]], AS.isetp_reg(5, 'LT', 114, 123, pp=5)) and same(body[p5[-2]], AS.isetp_imm(5, 'GE', 114, 0, pp=5))
           and same(body[p5[-3]], AS.isetp_reg(5, 'EQ', 119, 122, pp=5)) and same(body[p5[-2] - 1], AS.imad_imm(114, 99, 0xffffffff, rc=115)), p5)
        ok('P3 the prefetch address is made only from R115 (low word) and R119 (high word bits 9:0) after the range check, as node address / 128 times 128',
           same(body[c_ - 3], AS.imad_imm(112, 115, 128)) and same(body[c_ - 2], AS.shr_u32(114, 115, 25)) and same(body[c_ - 1], AS.imad_imm(113, 119, 128, rc=114)), c_)
        other_ = (0x986, 0x918, 0x947, 0x945, 0x941, 0x94d, 0x20c, 0x80c, 0x98f)
        wr_ = lambda r: [i for i, b in enumerate(body[:ex]) if low12(b) not in other_ and low12(b) not in TTU and fb(b, 16) == r]
        rng_ok = all(len(wr_(r)) == 1 and low12(body[wr_(r)[0]]) == 0x981 and fb(body[wr_(r)[0]], 24) == 92 and ((W(body[wr_(r)[0]]) >> 40) & 0xffffff) == 4 * w for r, w in ((99, 91), (122, 92), (123, 93)))
        ok('P4 the range registers R99 R122 R123 are each written once, by a load of constant word 91, 92, 93 (GAS address / 128, address >> 39, size / 128)', rng_ok, [wr_(r) for r in (99, 122, 123)])
    if meta.get('rtnn') and meta.get('dec'):   # D rules (2026-12-09, Warp_1 c): sessions append candidate runs to the warp's shared buffer; all 32 lanes drain it after reconverging
        from ttu.rehost import asm as AS
        D, wp = meta['dec'], meta['warp']; fb = lambda b, lo: (W(b) >> lo) & 0xff; off24 = lambda b: (W(b) >> 40) & 0xffffff
        same = lambda b, c: (W(b) & ((1 << 105) - 1)) == (W(c) & ((1 << 105) - 1))
        nop_wait = lambda i: low12(body[i]) == 0x918 and wt(body[i]) == 0x3f
        tg = lambda i: i + 1 + sbo(body[i]) // 16
        e, th, region = D['e'], D['th'], D['region']; top, lb = meta['loop_top'], meta['loop_bra']
        brs = [i for i, b in enumerate(body[:ex]) if low12(b) in (0x947, 0x949, 0x943)]
        bsync1 = lb + 1
        exp = wp['exits'] + [D['skip'], lb, D['dexit'], D['pbra'], D['dbra'], D['phase_bra'], wp['back_bra']]
        ok('D1 exactly these branches before EXIT: two chunk exits, the finished lane skip to BSYNC B1, the session loop (@P5, to the stall 15 NOP), the drain exit (@P1), the point loop (@P3), the next entry, the next phase (@P5), the next chunk',
           brs == exp and all(low12(body[i]) == 0x947 for i in brs) and [pred(body[i]) for i in brs] == [(1, 0), (1, 0), (1, 0), (5, 0), (1, 0), (3, 0), (7, 0), (5, 0), (7, 0)]
           and [tg(i) for i in brs] == [ex, ex, bsync1, top, D['bsync2'], D['ptop'], D['dtop'], D['phase_top'], wp['chunk_top']]
           and top == g - 1 and stall(body[top]) == 15 and wp['back_bra'] == ex - 1 and wp['chunk_top'] < D['phase_top'] < D['skip'] < top < lb < D['drain'] < D['dtop'] < D['ptop'] < D['pbra'] < D['dbra'] < D['phase_bra'] < wp['back_bra']
           and all(nop_wait(i) for i in (wp['chunk_top'], D['phase_top'], D['dtop'])), (brs, [tg(i) for i in brs], exp))
        bs = [(i, fb(body[i], 16) & 15, tg(i)) for i, b in enumerate(body[:ex]) if low12(b) == 0x945]; by = [(i, fb(body[i], 16) & 15) for i, b in enumerate(body[:ex]) if low12(b) == 0x941]
        ok('D2 three convergence barriers, properly nested: B1 around the session loop (the drain starts after its BSYNC), B2 around the drain loop, B3 around the point loop; no BAR.SYNC, no call',
           [x[1] for x in bs] == [1, 2, 3] and [x[1] for x in by] == [1, 3, 2] and [x[2] for x in bs] == [by[0][0] + 1, by[2][0] + 1, by[1][0] + 1]
           and by[0][0] == bsync1 and by[2][0] == D['bsync2'] and bs[0][0] == D['phase_top'] + 1 and bs[1][0] < D['dtop'] < D['dexit'] < bs[2][0] < D['ptop'] and D['pbra'] < by[1][0] < D['dbra'] < D['bsync2']
           and not any(low12(b) in (0xb1d, 0x943) for b in body), (bs, by))
        am = [(i, pred(body[i]), fb(body[i], 24), off24(body[i])) for i, b in enumerate(body[:ex]) if low12(b) == 0x38c]
        qh = (1, 2, 5, 6)
        ok('D3 shared atomics: one append count add (@P4, [R117 + 0]) and four per query count adds (@P1 @P2 @P5 @P6, [R109 + 16]) in the point loop; all add the constant 1',
           [(p, a, o) for _, p, a, o in am] == [((4, 0), 117, 0)] + [((q, 0), 109, 16) for q in qh] and am[0][0] > g + GL and am[0][0] < lb and all(D['ptop'] < i < D['pbra'] for i, *_ in am[1:])
           and all(fb(body[i], 32) == 97 for i, *_ in am) and same(body[am[0][0] - 1], AS.iadd3_imm(97, AS.RZ, 1, pg=(4, 0))), am)
        sts_ = [(i, pred(body[i]), fb(body[i], 24), off24(body[i])) for i, b in enumerate(body[:ex]) if low12(b) == 0x388]
        lds_ = [(i, fb(body[i], 24), off24(body[i])) for i, b in enumerate(body[:ex]) if low12(b) == 0x984]
        ok('D4 shared stores: query origin and neighbor count at chunk start ([R96 + 144/148/152], [R97 + 16]), the count reset ([R117 + 0], @P1 lane 0) twice, and the entry pair [R102 + 656/660] @P5',
           [(a, o) for _, _, a, o in sts_] == [(96, 144), (96, 148), (96, 152), (97, 16), (117, 0), (102, 656), (102, 660), (117, 0)] and [p for _, p, _, _ in sts_] == [(7, 0)] * 4 + [(1, 0), (5, 0), (5, 0), (1, 0)], sts_)
        ok('D5 shared loads: the entry count [R117 + 0] twice, the entry [R102 + 656/660], the origin [R105 + 144/148/152], the final count [R9 + 16]',
           [(a, o) for _, a, o in lds_] == [(117, 0), (117, 0), (102, 656), (102, 660), (105, 144), (105, 148), (105, 152), (9, 16)], lds_)
        ap = D['append']; slot = [i for i in range(ap, ap + 8) if low12(body[i]) in (0x80c, 0x40c)]
        shr_i = [i for i, b in enumerate(body[:ex]) if same(b, AS.shr_u32(117, 3, 5))]
        s2r3 = [i for i, b in enumerate(body[:ex]) if low12(b) == 0x919 and fb(b, 16) == 3 and ((W(b) >> 72) & 0xff) == 0x21]
        tid_ok = len(shr_i) == 1 and len(s2r3) == 1 and s2r3[0] < shr_i[0] < wp['chunk_top'] and not any(fb(body[i], 16) == 3 and low12(body[i]) not in (0x918, 0x947, 0x20c, 0x80c, 0x986) for i in range(s2r3[0] + 1, shr_i[0]))
        ok('D6 buffer bounds: the region of a warp is R117 = (tid >> 5) x region (tid = SR_TID.X in R3 from the prologue, not yet overwritten), region >= 656 + 8 e; entries are written only while slot < e (ISETP.LT P5 R98, e AND P4), at R102 = R98 x 8 + R117; lanes stay in the session loop only while the count is below e - 64',
           region >= 656 + 8 * e and th == max(e - 64, 1) and e >= 64 and len(slot) == 1 and same(body[slot[0]], AS.isetp_imm(5, 'LT', 98, e, pp=4)) and same(body[slot[0] + 1], AS.imad_imm(102, 98, 8, rc=117))
           and sum(1 for b in body[:ex] if same(b, AS.imad_imm(117, 117, region))) == 1 and tid_ok
           and same(body[lb - 1], AS.isetp_imm(5, 'LT', 98, th, pp=4)) and same(body[lb - 4], AS.iadd3_imm(116, AS.RZ, 1, pg=(4, 0))) and same(body[lb - 5], AS.iadd3_imm(116, AS.RZ, 0)) and nop_wait(lb - 2), (e, th, region, slot))
        pbr, dbr, phb = D['pbra'], D['dbra'], D['phase_bra']
        ok('D7 loop bounds: entry index R96 starts at the lane and grows by 32 until >= count; points R121 drop by 4 until <= 0; a new phase only if VOTE.ANY (R116 != 0), and R116 = 0 lanes skip the session loop',
           same(body[D['dexit'] - 1], AS.isetp_reg(1, 'GE', 96, 98)) and same(body[dbr - 1], AS.iadd3_imm(96, 96, 32)) and same(body[pbr - 1], AS.isetp_imm(3, 'GT', 121, 0)) and same(body[pbr - 2], AS.iadd3_imm(121, 121, -4 & 0xffffffff))
           and same(body[phb - 2], AS.isetp_imm(5, 'NE', 116, 0)) and low12(body[phb - 1]) == 0x806 and same(body[D['skip'] - 1], AS.isetp_imm(1, 'EQ', 116, 0))
           and [i for i in range(D['drain'], phb) if low12(body[i]) not in (0x986, 0x918, 0x947, 0x945, 0x941, 0x20c, 0x80c, 0x388, 0x806) and fb(body[i], 16) == 96] == [D['drain'] + 2, dbr - 1], '')
        nostore = (0x986, 0x918, 0x947, 0x945, 0x941, 0x94d, 0x20c, 0x80c, 0x20b, 0x388, 0x806)   # stores, branches, barriers, compares (predicate destinations), vote (Rd = RZ)
        dst = {fb(body[i], 16) for i in range(D['drain'], phb) if low12(body[i]) not in nostore} - {255}
        allow = {40, 41, 42, 43, 64, 65, 96, 98, 97, 100, 101, 102, 103, 105, 108, 109, 114, 115, 121} | {r + j for r in (72, 76, 84, 104) for j in range(4)}
        ok('D8 the drain writes only registers the session loop does not carry', dst <= allow, sorted(dst - allow))
        st_i = [i for i in range(D['drain'], phb) if low12(body[i]) == 0x986]
        ok('D9 four neighbor stores, in the point loop: through [R64.64 + 32] @P1 @P2 @P5 @P6, each after its atomic: wait, ISETP.LT Pj R108, cap AND Pj, R64 = R108 x 4 + R114, R65 = R115',
           len(st_i) == 4 and all(D['ptop'] < i < D['pbra'] for i in st_i) and [(fb(body[i], 24), off24(body[i]), pred(body[i])) for i in st_i] == [(64, 32, (q, 0)) for q in qh]
           and all(same(body[i - 3], AS.isetp_imm(q, 'LT', 108, meta['cap'], pp=q)) and same(body[i - 2], AS.imad_imm(64, 108, 4, rc=114)) and same(body[i - 1], AS.mov(65, 115)) and nop_wait(i - 4) and low12(body[i - 5]) == 0x38c for i, q in zip(st_i, qh))
           and any(same(body[i], AS.imad_imm(114, 108, 4 * (meta['cap'] + 16), rc=4)) for i in range(D['dtop'], D['ptop'])) and any(same(body[i], AS.imad_imm(108, 11, 0xffffffff, rc=43)) for i in range(D['dtop'], D['ptop'])), st_i)
    if meta.get('rtnn') and meta.get('knn'):   # K rules (2026-12-04, kNN heap in registers; model/design_knn_rehost.md)
        inr = meta.get('inner'); top_i = meta['loop_top']
        kk = int(meta.get('knn_k', 16))   # heap entries (2026-12-06, Jack: from the build's metadata, default 16 = every earlier build). Layout: distances R128.., ids R(128+K).., three masks R(128+2K)..R(130+2K)
        heap = range(128, 128 + 2 * kk + 3); other = (0x986, 0x918, 0x947, 0x945, 0x941, 0x94d)
        ok('K0 knn: heap entries K from the metadata (default 16) is 1..61 and the recorded top register is the last mask register R%d' % (130 + 2 * kk), 1 <= kk <= 61 and meta.get('top_reg') == 130 + 2 * kk, (kk, meta.get('top_reg')))
        wr = [i for i, b in enumerate(body[:ex]) if low12(b) not in other and low12(b) not in TTU and ((W(b) >> 16) & 0xff) in heap]
        init = [i for i in wr if i < top_i]; inloop = [i for i in wr if i >= top_i]
        ok('K1 knn: no store inside the inner loop', inr is None or not any(low12(body[i]) == 0x986 for i in range(inr[0], inr[1])), '')
        ok('K2 knn: the heap and mask registers R128..R(130+2K) (K = 16: R162) are written only by 2K initializations (K = 16: 32) before the loop and by @P4 instructions inside the inner loop',
           len(init) == 2 * kk and all(low12(body[i]) == 0x810 for i in init) and (not inloop or (inr is not None and all(inr[0] <= i < inr[1] and (pred(body[i]) in (((1, 0), (2, 0), (5, 0), (6, 0)) if meta.get('knn4') else ((4, 0),)) or low12(body[i]) == 0x918) for i in inloop))), (len(init), len(inloop)))
        ok('K3 knn: no traversal unit instruction names a heap register',
           not any(((W(b) >> lo) & 0xff) in heap for b in body if low12(b) in TTU for lo in ((32, 64) if low12(b) == ST else (16, 64) if low12(b) == LD else ())), '')
        if meta.get('knn4'):
            ok('K5 knn4: no traversal unit instruction names a point register R72..R79, R84..R87',
               not any(((W(b) >> lo) & 0xff) in (72, 73, 74, 75, 76, 77, 78, 79, 84, 85, 86, 87) for b in body if low12(b) in TTU for lo in ((32, 64) if low12(b) == ST else (16, 64) if low12(b) == LD else ())), '')
        ok('K4 knn: inside the inner loop only P3 is written by a compare (knn4: also P1 P2 P5 P6, never P0 or P4)', inr is None or all(((W(body[i]) >> 81) & 7) in ((1, 2, 3, 5, 6) if meta.get('knn4') else (3,)) for i in range(inr[0], inr[1]) if low12(body[i]) in (0x20c, 0x20b, 0x80c, 0x80b)), '')
    regs = int(next(l for l in os.popen('cuobjdump --dump-resource-usage %s' % path).read().split('Function ttu_one:')[1].split('\n') if 'REG:' in l).split('REG:')[1].split()[0])
    top = meta.get('top_reg', 95)
    ok('B14 declared registers >= highest register used + 3 (R%d)' % top, regs >= top + 3, regs)
    if meta.get('regs'):
        from build_patch import regcount_fields
        f = regcount_fields(bytes(p.data), meta['section'])
        vals = [(sh, [v for _, v in at]) for _, sh, at in f]
        ok('B14 sh_info and EIATTR_REGCOUNT both equal the requested count',
           f and all(sh == meta['regs'] and at == [meta['regs']] for sh, at in vals), vals)
    ok('B14 no stack (template did not spill into what we run)', 'STACK:0' in os.popen('cuobjdump --dump-resource-usage %s' % path).read().split('Function ttu_one:')[1].split('\n')[1], '')
    for name, good, info in res:
        print('%-55s %s %s' % (name, 'PASS' if good else 'FAIL', info))
    allok = all(r[1] for r in res)
    if allok:
        open(path + '.checked', 'w').write(sha)
    print('ALL PASS' if allok else 'FAILED', sha)
    return allok


if __name__ == '__main__':
    sys.exit(0 if check(sys.argv[1]) else 1)

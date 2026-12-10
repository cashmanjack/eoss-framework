"""Warp_1: the rehosted radius search loop of FatLeaf_1 (cluster leaves, one or four candidates per iteration), with
  --dyn   persistent warps: each warp takes chunks of 32 queries from an atomic counter (address in words 10, 11 of the lane records; counter word 0 = next chunk,
          word 1 = number of chunks) until none is left. The launch can have fewer lanes than there are queries.
  --pf    after each session, prefetch the first pending BVH node into L1 (prefetch_pending). --pfc: the same plus two counters per lane in slots 3, 4 (not with --prof).
  --dec E decoupled candidate test (needs --dyn --quad): sessions append runs to a shared memory buffer of E entries per warp, and all 32 lanes drain it together. The launch needs
          region_bytes(E) of shared memory per warp.
  --prof  per lane clocks: CS2R SR_CLOCKLO and SR_GLOBALTIMERLO before the first load, again after the loop, S2R SR_SMID. Out record: 0 count, 1 sessions, 2 rounds left,
          3 start clock, 4 end clock, 5 SMID, 6 start timer, 7 end timer, 8.. neighbour ids (without --prof the same layout, words 3..7 unused).
Without --prof the code is build_fat's except the store cursor starts at word 8.

    build_warp.py --stage 0|1 --bin HOST --out OUT [--rounds N] [--k K] [--quad] [--prof] [--cap C]
"""
import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'rehost')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'harness', 'setup3'))
import build_rtnn as R   # noqa: E402  constants only (register layout of the checked kernel)
BP, A, EG, B, W, field, low12, pred_bits = R.BP, R.A, R.EG, R.B, R.W, R.field, R.low12, R.pred_bits
BinaryPatcher, elf, ctrl = R.BinaryPatcher, R.elf, R.ctrl
IN_PTR, OUT_PTR, QP, QA, R_STEP, R_LANE = R.IN_PTR, R.OUT_PTR, R.QP, R.QA, R.R_STEP, R.R_LANE
QH = R.QH
R_CNT, R_SES, R_T0S, R_T1S, R_LEFT, R_CUR, R_TMP, R_CNT2 = R.R_CNT, R.R_SES, R.R_T0S, R.R_T1S, R.R_LEFT, R.R_CUR, R.R_TMP, R.R_CNT2
R_CAND, R_OFF = 122, 123
R_LN, MAX_CHUNKS = 11, 1 << 20
PF_IN = {99: 91, 122: 92, 123: 93}   # register: constant word. GAS address / 128 (low 32 bits), GAS address >> 39, GAS size / 128
R_PC0, R_PG0, R_PC1, R_PG1, R_SMID, SR_SMID, OUT_IDS = 48, 50, 80, 88, 124, 0x43, 8   # SR_VIRTUALSMID; 64 bit pairs 48:49, 50:51, 80:81, 88:89   # --stats: candidates of this answer x 1024; --table: byte offset inside the cluster


def atomg_add(rd, ra, rb, pg):
    """@Pg ATOMG.E.ADD.STRONG.GPU PT, Rd, [Ra.64], Rb from the EoSS encoder, in the memory descriptor form with UR4 (the prologue's descriptor, as the template's loads). Writes scoreboard 2, reads under 3.
    Stall 6: a wait right after a short stall can pass before the scoreboard is set (F691)."""
    return A._b('atomg_uniform__Ra64', {'e': 1, 'op': 0, 'cop': 1, 'sz': 0, 'Pu': 'PT', 'Rd': A.R(rd), 'Ra': A.R(ra), 'input_reg_sz_32_dist': 1, 'Ra_URc': 4, 'Ra_offset': 0, 'Rb': A.R(rb), 'memdesc': 1, 'mem': 7},
                pg=(pg, 0), stall=6, wr=2, rd=3)


def shfl_lane0(rd, rs):
    """SHFL.IDX PT, Rd, Rs, RZ, 0x1f from the EoSS encoder: every lane gets lane 0's Rs. Writes scoreboard 2."""
    return A._b('shfl__RRI', {'shflmd': 0, 'Pu': 'PT', 'Rd': A.R(rd), 'Ra': A.R(rs), 'Rb': 'RZ', 'Sc': 31}, stall=6, wr=2, rd=3)


def prefetch_pending(count):
    """After a session: CCTL.E.PF1 of the first pending BVH node. The two words of TTULD 0x3C0 are (R56, R57) and (R58, R59), low word first; a node entry has node address / 128 in the low word,
    address bits 39 and up in high word bits 9:0 and 0x48 in bits 23:16 (model/results_nodeentry.md). Prefetched only if the address lies inside our own GAS (PF_IN), so a wrong reading
    of a word cannot fault. count adds node words seen to R110 and addresses in range to R111. Temporaries R112:113 (address), R114, R115, R119; predicate P5."""
    NODE = 0x480000
    c = [A.lop3_imm(114, 57, 0xff0000, A.RZ, 0xC0, stall=6), A.isetp_imm(5, 'EQ', 114, NODE),
         A.mov(115, 56, stall=1), A.mov(119, 57, stall=1), A.mov(115, 58, pg=(5, 1), stall=1), A.mov(119, 59, pg=(5, 1), stall=6),
         A.lop3_imm(114, 119, 0xff0000, A.RZ, 0xC0, stall=6), A.isetp_imm(5, 'EQ', 114, NODE)]
    if count: c.append(A.iadd3_imm(R_T0S, R_T0S, 1, pg=(5, 0), stall=6))
    c += [A.lop3_imm(119, 119, 0x3ff, A.RZ, 0xC0, stall=6), A.isetp_reg(5, 'EQ', 119, 122, pp=5),
          A.imad_imm(114, 99, 0xffffffff, rc=115, stall=6), A.isetp_imm(5, 'GE', 114, 0, pp=5), A.isetp_reg(5, 'LT', 114, 123, pp=5)]
    if count: c.append(A.iadd3_imm(R_T1S, R_T1S, 1, pg=(5, 0), stall=6))
    c += [A.imad_imm(112, 115, 128, stall=6), A.shr_u32(114, 115, 25, stall=6), A.imad_imm(113, 119, 128, rc=114, stall=6),
          A._b('cctl__sImmOffset', {'e': 1, 'mode': 0, 'op': 0, 'Ra': A.R(112), 'Ra_offset': 0}, pg=(5, 0), stall=2)]
    return c


# ---- --dec: shared memory forms from the EoSS encoder (bit identical to nvcc 12.8's below the control word, checked on the CPU) ----
SH_N, SH_CNT, SH_ORG, SH_E = 0, 16, 144, 656   # byte offsets in a warp's region: entry count, 32 neighbor counts, 32 query origins (x y z pad), entries of 8 bytes
R_PEND, R_SB = 116, 117


def region_bytes(e):
    return (SH_E + 8 * e + 255) // 256 * 256


def lds(rd, ra, off=0, pg=None):
    return A._b('lds__sImmOffset', {'sz': 4, 'Rd': A.R(rd), 'Ra': A.R(ra), 'stride': 0, 'Ra_offset': off}, pg, 6, wr=2)


def sts(ra, rb, off=0, pg=None):
    return A._b('sts__sImmOffset', {'sz': 4, 'Ra': A.R(ra), 'stride': 0, 'Ra_offset': off, 'Rb': A.R(rb)}, pg, 6, rd=3)


def atoms_add(rd, ra, rb, off=0, pg=None):
    return A._b('atoms__RaNonRZ', {'op': 0, 'sz': 0, 'Rd': A.R(rd), 'Ra': A.R(ra), 'stride': 0, 'Ra_offset': off, 'Rb': A.R(rb)}, pg, 6, wr=2, rd=3)


def vote_any(pu, pp):
    return A._b('vote_', {'num': 1, 'Rd': 'RZ', 'Pu': A.P(pu), 'Pp': A.P(pp), 'input_reg_sz_32_dist': 0}, None, 13)


def wait_all(stall=2):
    return ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=stall)


def dec_append(e):
    """After a session, instead of testing the candidates: @P4 (the session returned a run) take a slot of the warp's buffer and store (point pointer low word, points << 8 | lane)."""
    return [A.iadd3_imm(97, A.RZ, 1, pg=(4, 0), stall=6), atoms_add(98, R_SB, 97, SH_N, pg=(4, 0)), wait_all(2),
            A.isetp_imm(5, 'LT', 98, e, pp=4), A.imad_imm(102, 98, 8, rc=R_SB, stall=6), A.imad_imm(103, R_CNT2, 256, rc=R_LN, stall=6),
            sts(102, 100, SH_E, pg=(5, 0)), sts(102, 103, SH_E + 4, pg=(5, 0))]


def dec_drain(stg3, field, pred_bits, cap, ow):
    """All 32 lanes, converged: lane i takes entries i, i + 32, ... and tests their points four at a time; a hit takes the query's next neighbor slot with an atomic and stores the point id there.
    Uses only registers the session loop does not carry: 40..43, 64, 65, 72..79, 84..87, 96..98, 100..109, 114, 115, 121. Returns (code, marks); branch targets are filled in here."""
    c = [wait_all(2), lds(98, R_SB, SH_N), A.mov(96, R_LN, stall=6), wait_all(6)]
    mk = {}
    mk['bssy2'] = len(c); c.append(None)
    mk['dtop'] = len(c); c += [wait_all(2), A.isetp_reg(1, 'GE', 96, 98)]
    mk['dexit'] = len(c); c.append(None)
    c += [A.imad_imm(102, 96, 8, rc=R_SB, stall=6), lds(100, 102, SH_E), lds(103, 102, SH_E + 4), wait_all(6),
          A.lop3_imm(43, 103, 0x1f, A.RZ, 0xC0, stall=6), A.shr_u32(R_CNT2, 103, 8, stall=6),
          A.imad_imm(105, 43, 16, rc=R_SB, stall=6), lds(40, 105, SH_ORG), lds(41, 105, SH_ORG + 4), lds(42, 105, SH_ORG + 8),
          A.imad_imm(109, 43, 4, rc=R_SB, stall=6), A.mov(101, 7, stall=6),
          A.imad_imm(108, R_LN, 0xffffffff, rc=43, stall=6), A.imad_imm(114, 108, 4 * ow, rc=4, stall=6), A.mov(115, 5, stall=6),   # out pointer of the owning query (the host keeps the out buffer inside one 4 GB window)
          A.iadd3_imm(97, A.RZ, 1, stall=6), wait_all(6)]
    mk['bssy3'] = len(c); c.append(None)
    mk['ptop'] = len(c)
    ld = lambda j: (int.from_bytes(A.ldg(QP[j], 100, 16 * j, sb=2, stall=1 if j < 3 else 4), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little')
    c += [ld(j) for j in range(4)]
    c += [A.isetp_imm(QH[j], 'GT', R_CNT2, j, stall=13) for j in range(4)]
    c.append(wait_all(2))
    c += [A.fadd_neg(p_ + a, p_ + a, q, stall=1) for p_ in QP for a, q in enumerate((40, 41, 42))]
    c.append(A.nop(6))
    c += [A.fmul(p_, p_, p_, stall=2) for p_ in QP]
    c += [A.ffma(p_, p_ + 1, p_ + 1, p_, stall=2) for p_ in QP]
    c += [A.ffma(p_, p_ + 2, p_ + 2, p_, stall=5 if p_ == QP[-1] else 2) for p_ in QP]
    c += [A.fsetp_le(QH[j], QP[j], 8, pp=QH[j], stall=13 if j == 3 else 1) for j in range(4)]
    for j in range(4):
        h = (QH[j], 0); p_ = QP[j]
        st = field(field(field(stg3, 24, 64), 32, p_ + 3), 40, 4 * OUT_IDS, 24)
        c += [atoms_add(108, 109, 97, SH_CNT, pg=h), wait_all(2), A.isetp_imm(QH[j], 'LT', 108, cap, pp=QH[j]),
              A.imad_imm(64, 108, 4, rc=114, stall=6), A.mov(65, 115, stall=6), ctrl.write_control(pred_bits(st, QH[j]), stall=2, rd_bar=3, wt_bar=0), wait_all(2)]
    c += [A.iadd3_imm(100, 100, 64, stall=6), A.iadd3_imm(R_CNT2, R_CNT2, (-4) & 0xffffffff, stall=6), A.isetp_imm(3, 'GT', R_CNT2, 0)]
    mk['pbra'] = len(c); c.append(None)
    mk['bsync3'] = len(c); c.append(BP.bsync(3))
    c.append(A.iadd3_imm(96, 96, 32, stall=6))
    mk['dbra'] = len(c); c.append(None)
    mk['bsync2'] = len(c); c.append(BP.bsync(2))
    c[mk['bssy2']] = BP.bssy(2, (mk['bsync2'] + 1 - (mk['bssy2'] + 1)) * 16)
    c[mk['dexit']] = BP.bra_fwd(1, 7, (mk['bsync2'] - (mk['dexit'] + 1)) * 16)
    c[mk['bssy3']] = BP.bssy(3, (mk['bsync3'] + 1 - (mk['bssy3'] + 1)) * 16)
    c[mk['pbra']] = BP.bra_back(3, 7, (mk['ptop'] - (mk['pbra'] + 1)) * 16)
    c[mk['dbra']] = BP.bra_back(7, 7, (mk['dtop'] - (mk['dbra'] + 1)) * 16)
    return c, mk


def build(stage, binpath, out, rounds, k=1, quad=False, prof=False, cap=64, dyn=False, pf=False, pfc=False, dec=0):
    assert not dec or (dyn and quad and not prof and not pfc and 32 <= dec <= 4096), '--dec needs --dyn --quad, no clock or prefetch counters'
    th = max(dec - 64, 1) if dec else 0   # lanes leave the session loop once the buffer holds this many entries
    table = stats = trace = False
    width = 4 if quad else 1
    assert k >= 1 and k & (k - 1) == 0 and k <= 64, '--k: a power of two up to 64'
    assert not table or k >= width, '--table: K at least the loop width'
    assert cap == 64 or 64 < cap < 1 << 20
    assert not trace or rounds <= 64, '--trace: the trace area holds 64 sessions per lane'
    CAP, OUT_WORDS, QUAD_OUT_WORDS = cap, cap + 16, cap + 16
    PERLANE = dict(R.PERLANE)
    if trace: PERLANE.update({18: 10, 19: 11})
    p = BinaryPatcher(binpath)
    sec = [s for s in p.sections if s[2].endswith('.ttu_one')]
    assert len(sec) == 1
    ins = list(elf.iter_instructions(p.data, sec[0])); orig = [b for _, b in ins]
    imm = lambda b: (W(b) >> 40) & 0xffffff
    ldg = {imm(b) // 4: b for b in orig if low12(b) == 0x981}
    stg = {imm(b) // 4: b for b in orig if low12(b) == 0x986}
    wide = [b for b in orig if low12(b) in (0x625, 0x825)]
    assert sorted(ldg) == list(range(96)) and sorted(stg) == list(range(96)) and len(wide) == 2, 'template layout changed'
    prologue = orig[:orig.index(wide[0])]
    pt = lambda b: ((W(b) >> 12) & 7) == 7 and ((W(b) >> 15) & 1) == 0
    ex = [i for i, b in enumerate(orig) if low12(b) == 0x94d and pt(b)]
    assert ex and low12(orig[ex[0] + 1]) == 0x947

    body = list(prologue)
    inputs = sorted(set(BP.INPUTS) | set(R.EXTRA_IN) | ({18, 19} if trace else set()))
    exits = []; chunk_top = None
    if not dyn:
        body.append(field(field(wide[0], 16, IN_PTR), 24, 255))
        body.append(A.imad_imm(R_LANE, 0, R.LANE_WORDS, stall=6))
        body.append(field(field(wide[0], 16, R_LANE), 24, R_LANE))
        body.append(A.imad_imm(4, 0, QUAD_OUT_WORDS if quad else OUT_WORDS, stall=6))
        body.append(wide[1])
        if prof:
            body += [BP.cs2r_clock(R_PC0), BP.cs2r_globaltimer(R_PG0), BP.s2r_sr(R_SMID, SR_SMID)]
        for r in inputs:
            if r in PERLANE: continue
            body.append(field(field(ldg[r], 16, r), 24, IN_PTR))
        if pf: body += [A.ldg(r, IN_PTR, 4 * w, sb=2, stall=4) for r, w in PF_IN.items()]
        body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
        body += [A.mov(IN_PTR, R_LANE, stall=1), A.mov(IN_PTR + 1, R_LANE + 1, stall=6)]
        for r in inputs:
            if r in PERLANE:
                body.append(field(field(field(ldg[r], 16, r), 24, IN_PTR), 40, 4 * (96 + PERLANE[r]), 24))
    else:
        wait = lambda stall=2: ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=stall)
        wptr = field(field(wide[0], 16, R_LANE), 24, R_LANE)
        body.append(A.lop3_imm(R_LN, 0, 0x1f, A.RZ, 0xC0, stall=6))                       # lane in the warp (R0 = flat lane number; the loop below reuses R0)
        if dec: body += [A.shr_u32(R_SB, 3, 5, stall=6), A.imad_imm(R_SB, R_SB, region_bytes(dec), stall=6)]
        body.append(field(field(wide[0], 16, IN_PTR), 24, 255))                           # R92:93 = in (constant record)
        body.append(A.imad_imm(R_LANE, 0, R.LANE_WORDS, stall=6)); body.append(wptr)
        body += [wait(6), A.ldg(18, R_LANE, 4 * (96 + 10), sb=2, stall=1), A.ldg(19, R_LANE, 4 * (96 + 11), sb=2, stall=4)]   # counter address
        chunk_top = len(body)
        body.append(wait(6))
        if prof:
            body += [BP.cs2r_clock(R_PC0), BP.cs2r_globaltimer(R_PG0), BP.s2r_sr(R_SMID, SR_SMID), wait(8)]
        body += [A.isetp_imm(1, 'EQ', R_LN, 0, stall=13), A.iadd3_imm(96, A.RZ, 1, stall=6), atomg_add(97, 18, 96, pg=1), wait(2),
                 shfl_lane0(97, 97), wait(2), A.ldg(98, 18, 4, sb=2, stall=4), wait(2)]
        body += [A.isetp_reg(1, 'GE', 97, 98), ctrl.NOP_BYTES]; exits.append(len(body) - 1)
        body += [A.isetp_imm(1, 'GE', 97, MAX_CHUNKS), ctrl.NOP_BYTES]; exits.append(len(body) - 1)
        # Both IMAD.WIDE instructions take their multiplier 4 from R5 (the prologue's MOV32I). wide[1] writes R4:R5 = the out pointer, so the lane pointer comes first and R5 is set again
        # every chunk (stage 0 fault of 2026-12-09: the order was reversed and the second wide multiplied by the out pointer's high word).
        body += [A.imad_imm(96, 97, 32, rc=R_LN, stall=6),                                # query number
                 A.iadd3_imm(5, A.RZ, 4, stall=6),
                 A.imad_imm(R_LANE, 96, R.LANE_WORDS, stall=6), wptr,
                 A.imad_imm(4, 96, QUAD_OUT_WORDS if quad else OUT_WORDS, stall=6), wide[1], wait(6)]
        body += [A.ldg(r, IN_PTR, 4 * r, sb=2, stall=1) for r in inputs if r not in PERLANE]
        body += [field(field(field(ldg[r], 16, r), 24, R_LANE), 40, 4 * (96 + PERLANE[r]), 24) for r in inputs if r in PERLANE]
        if pf: body += [A.ldg(r, IN_PTR, 4 * w, sb=2, stall=4) for r, w in PF_IN.items()]
        body.append(wait(6))
    body.append(A.iadd3_imm(R_CNT, A.RZ, 0)); body.append(A.iadd3_imm(R_SES, A.RZ, 0))
    body.append(A.iadd3_imm(R_T0S, A.RZ, 0)); body.append(A.iadd3_imm(R_T1S, A.RZ, 0))
    body.append(A.iadd3_imm(R_LEFT, A.RZ, rounds))
    if not dec: body.append(A.iadd3_imm(R_CUR, OUT_PTR, 4 * OUT_IDS, stall=6)); body.append(A.mov(R_CUR + 1, OUT_PTR + 1))
    if quad and not dec:
        body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))
        body += [A.mov(a + 1, R_CUR + 1, stall=6 if a == QA[-1] else 1) for a in QA]
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body += [A.mov(c, r, stall=6 if c == R.COPY_REGS[-1] else 1) for c, r in zip(R.COPY_REGS, R.RELOAD)]
    bssy1_at = phase_top = skip_at = None
    if dec:
        body += [A.imad_imm(96, R_LN, 16, rc=R_SB, stall=6), sts(96, 82, SH_ORG), sts(96, 83, SH_ORG + 4), sts(96, 12, SH_ORG + 8),
                 A.imad_imm(97, R_LN, 4, rc=R_SB, stall=6), sts(97, A.RZ, SH_CNT), A.isetp_imm(1, 'EQ', R_LN, 0), sts(R_SB, A.RZ, SH_N, pg=(1, 0)),
                 A.iadd3_imm(R_PEND, A.RZ, 1, stall=6)]
        phase_top = len(body); body.append(wait_all(6))
    if dyn:
        bssy1_at = len(body); body.append(ctrl.NOP_BYTES)   # BSSY B1: the warp reconverges after the session loop, before the next chunk
    if dec:
        body.append(A.isetp_imm(1, 'EQ', R_PEND, 0)); skip_at = len(body); body.append(ctrl.NOP_BYTES)   # finished lanes wait at BSYNC B1
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body.append(EG.isetp_p0_true(ra=90))
    top = len(body)
    body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))
    g = len(body)
    body += EG.group() if stage == 1 else [ctrl.NOP_BYTES] * 19
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body += [A.iadd3_imm(R_SES, R_SES, 1, stall=2)]
    pf_at = None
    if pf:
        pf_at = len(body); body += prefetch_pending(pfc)
    if trace:
        for j, reg in enumerate(R.TRACE_REGS):
            body.append(field(field(field(stg[3], 24, 18), 32, reg), 40, 4 * j, 24))
        body += [ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2), A.iadd3_imm(18, 18, 128, stall=6)]
    P4 = (4, 0)
    body += [A.shr_u32(98, 33, 25, stall=6), A.isetp_imm(4, 'EQ', 98, 0x50, stall=13), A.isetp_reg(4, 'NE', 3, A.RZ, pp=4, stall=13),
             A.imad_imm(96, 44, 8, stall=4), A.shl64_hi(97, 44, 3, 45, stall=6), BP.lop3_abs_imm(4, R_CNT2, 33, 0x3f, 6)]
    if k > 1: body.append(A.imad_imm(R_CNT2, R_CNT2, k, pg=P4, stall=6))
    if stats: body += [A.imad_imm(R_CAND, R_CNT2, 1024, pg=P4, stall=6), A.iadd3(R_SES, R_SES, R_CAND, pg=P4, stall=6)]
    if table:
        body += [A.mov(101, 7, pg=P4, stall=1), A.iadd3_imm(R_OFF, A.RZ, 0, stall=6)]
    else:
        body += [A.imad_imm(100, 96, 2 * k, rc=6, pg=P4, stall=6), A.mov(101, 7, pg=P4, stall=6)]
    bssy_at = inner_top = inner_bra = bsync_at = None
    if dec:
        append_at = len(body); body += dec_append(dec)
    else:
      bssy_at = len(body); body.append(ctrl.NOP_BYTES)
      inner_top = len(body)
    if table:   # record word 0 -> cluster id -> point pointer = R6 + id x 16K + offset
        body += [A.ldg(98, 96, 0, pg=P4, sb=2, stall=4), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
                 A.imad_imm(100, 98, 16 * k, rc=6, pg=P4, stall=6), A.iadd3(100, 100, R_OFF, pg=P4, stall=6)]
    if dec:
        pass
    elif quad:
        P_, A_, H_ = QP, QA, QH
        ld = lambda j: (int.from_bytes(A.ldg(P_[j], 100, 16 * j, pg=P4, sb=2, stall=1), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little')
        body += [ld(j) for j in range(4)]
        cmps = [A.isetp_imm(H_[j], 'GT', R_CNT2, j, pp=4, stall=13 if j == 3 else 1) for j in range(1, 4)]
        body += [A.isetp_imm(1, 'GE', R_CNT, CAP, pp=4, stall=1), A.iadd3_imm(R_STEP, A.RZ, 4, pg=P4, stall=1), A.isetp_imm(3, 'GT', R_CNT2, 4, pp=4, stall=1)] + cmps + [
                 A.iadd3_imm(R_STEP, A.RZ, 0, pg=(1, 0), stall=4)]
        body.append(A.iadd3_imm(R_CNT2, R_CNT2, (-4) & 0xffffffff, pg=P4, stall=2))
        body += [A.isetp_reg(H_[0], 'EQ', A.RZ, A.RZ, pp=4, stall=1), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2)]
        body += [A.fadd_neg(p_ + a, p_ + a, q, pg=P4, stall=1) for p_ in P_ for a, q in enumerate((82, 83, 12))]
        body += [A.fmul(p_, p_, p_, pg=P4, stall=2) for p_ in P_]
        body += [A.ffma(p_, p_ + 1, p_ + 1, p_, pg=P4, stall=2) for p_ in P_]
        body += [A.ffma(p_, p_ + 2, p_ + 2, p_, pg=P4, stall=5 if p_ == P_[-1] else 2) for p_ in P_]
        body += [A.fsetp_le(H_[j], P_[j], 8, pp=H_[j], stall=13 if j == 3 else 1) for j in range(4)]
        for j in range(4):
            h = (H_[j], 0); a_, p_ = A_[j], P_[j]
            body += [A.mov(a_, R_CUR, stall=2), A.iadd3(R_CUR, R_CUR, R_STEP, pg=h, stall=2), A.iadd3_imm(R_CNT, R_CNT, 1, pg=h, stall=2),
                     pred_bits(field(field(field(stg[3], 24, a_), 32, p_ + 3), 40, 0, 24), H_[j])]
        body += [ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2)]
        if not table: body.append(A.iadd3_imm(100, 100, 64, pg=P4, stall=1))
    else:
        ld4 = (int.from_bytes(A.ldg(104, 100, 0, pg=P4, sb=2, stall=1), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little')
        body += [ld4,
                 A.isetp_imm(6, 'LT', R_CNT, CAP, pp=4, stall=1),
                 A.iadd3_imm(R_CNT2, R_CNT2, 0xffffffff, pg=P4, stall=4), A.isetp_reg(3, 'NE', R_CNT2, A.RZ, pp=4, stall=1),
                 ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
                 A.fadd_neg(102, 104, 82, pg=P4, stall=1), A.fadd_neg(103, 105, 83, pg=P4, stall=1), A.fadd_neg(109, 106, 12, pg=P4, stall=2),
                 A.fmul(108, 102, 102, pg=P4, stall=4), A.ffma(108, 103, 103, 108, pg=P4, stall=4), A.ffma(108, 109, 109, 108, pg=P4, stall=5),
                 A.fsetp_le(5, 108, 8, pp=4, stall=1), A.fsetp_le(6, 108, 8, pp=6, stall=13)]
        st = field(field(field(stg[3], 24, R_CUR), 32, 107), 40, 0, 24)
        body += [pred_bits(st, 6), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2)]
        if not table: body.append(A.iadd3_imm(100, 100, 16, pg=P4, stall=1))
        body += [A.iadd3_imm(R_CUR, R_CUR, 4, pg=(6, 0), stall=1), A.iadd3_imm(R_CNT, R_CNT, 1, pg=(5, 0), stall=1)]
    if table:   # next offset in the cluster; at its end the next record of the run
        body += [A.iadd3_imm(R_OFF, R_OFF, 16 * width, pg=P4, stall=6), BP.lop3_abs_imm(4, R_OFF, R_OFF, 16 * k - 1, 6),
                 A.isetp_imm(2, 'EQ', R_OFF, 0, pp=4, stall=13), A.iadd3_imm(96, 96, 8, pg=(2, 0), stall=6)]
    if not dec:
        inner_bra = len(body); body.append(BP.bra_back(3, 7, (inner_top - (inner_bra + 1)) * 16))
        bsync_at = len(body); body.append(BP.bsync(0))
        body[bssy_at] = BP.bssy(0, (bsync_at + 1 - (bssy_at + 1)) * 16)
    body += [BP.lop3(R_TMP, 56, 57, 58, 0xfe, 6), BP.lop3(R_TMP, R_TMP, 59, 60, 0xfe, 6), BP.lop3(R_TMP, R_TMP, 61, 70, 0xfe, 6), BP.lop3(0, R_TMP, 71, 255, 0xfc, 6, pu=2),
             A.iadd3_imm(R_LEFT, R_LEFT, 0xffffffff, stall=6), A.isetp_reg(4, 'NE', R_LEFT, A.RZ, pp=2, stall=13)]
    for d, s in ((2, 70), (3, 71), (70, 56), (71, 57), (32, 58), (33, 59), (44, 60), (45, 61)):
        body.append(A.mov(d, s, pg=(4, 0), stall=1))
    body += [A.mov(54, 62, pg=(4, 0), stall=1), A.lop3_imm(55, 55, 0x7C000000, 63, 0xE2, pg=(4, 0), stall=6)]
    body += [A.mov(r, c, pg=(4, 0), stall=6 if r == R.RELOAD[-1] else 1) for c, r in zip(R.COPY_REGS, R.RELOAD)]
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    if dec:   # R_PEND = this lane has another session (the state above is already rotated for it); it stays in the loop only while the buffer is below the threshold
        body += [A.iadd3_imm(R_PEND, A.RZ, 0, stall=6), A.iadd3_imm(R_PEND, A.RZ, 1, pg=(4, 0), stall=6), lds(98, R_SB, SH_N), wait_all(6), A.isetp_imm(5, 'LT', 98, th, pp=4)]
    loop_bra = len(body)
    body.append(BP.bra_back(5 if dec else 4, 7, (top - (loop_bra + 1)) * 16))
    bsync1_at = None
    if dyn:
        bsync1_at = len(body); body.append(BP.bsync(1))
        body[bssy1_at] = BP.bssy(1, (bsync1_at + 1 - (bssy1_at + 1)) * 16)
    dm = None
    if dec:
        body[skip_at] = BP.bra_fwd(1, 7, (bsync1_at - (skip_at + 1)) * 16)
        drain_at = len(body); code, mk = dec_drain(stg[3], field, pred_bits, CAP, QUAD_OUT_WORDS); body += code
        body += [A.isetp_imm(1, 'EQ', R_LN, 0), sts(R_SB, A.RZ, SH_N, pg=(1, 0)), A.isetp_imm(5, 'NE', R_PEND, 0), vote_any(5, 5)]
        phase_bra = len(body); body.append(BP.bra_back(5, 7, (phase_top - (phase_bra + 1)) * 16))
        body += [A.imad_imm(R_CNT, R_LN, 4, rc=R_SB, stall=6), wait_all(2), lds(R_CNT, R_CNT, SH_CNT), wait_all(6)]
        dm = {'phase_top': phase_top, 'skip': skip_at, 'append': append_at, 'drain': drain_at, 'phase_bra': phase_bra, 'e': dec, 'th': th, 'region': region_bytes(dec),
              **{k_: drain_at + v_ for k_, v_ in mk.items()}}
    body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))
    outs = [(0, R_CNT), (1, R_SES), (2, R_LEFT)]
    if prof:   # end clocks after the loop (each lane when it leaves it)
        body += [BP.cs2r_clock(R_PC1), BP.cs2r_globaltimer(R_PG1), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=8)]
        outs += [(3, R_PC0), (4, R_PC1), (5, R_SMID), (6, R_PG0), (7, R_PG1)]
    if pfc: outs += [(3, R_T0S), (4, R_T1S)]
    for slot, reg in outs:
        st_ = field(stg[slot], 32, reg)
        if dyn: st_ = ctrl.write_control(st_, stall=1, yield_=1, wr_bar=7, rd_bar=3, wt_bar=0)   # the next chunk rewrites R4 and these registers
        body.append(st_)
    back_bra = None
    if dyn:
        body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
        back_bra = len(body); body.append(BP.bra_back(7, 7, (chunk_top - (back_bra + 1)) * 16))
        end = len(body)
        for x in exits:
            body[x] = BP.bra_fwd(1, 7, (end - (x + 1)) * 16)
    body += [orig[ex[0]], orig[ex[0] + 1]]
    assert len(body) <= len(orig), (len(body), len(orig))
    body += [ctrl.NOP_BYTES] * (len(orig) - len(body))
    for (off, _), b in zip(ins, body):
        p.data[off:off + 16] = b
    old = BP.set_regcount(p.data, sec[0][2], 128); assert old
    p.save(out)
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
    meta = {'stage': stage, 'remap': False, 'regmap': {}, 'knn': None, 'knn_k': None, 'knn4': False, 'width': width, 'top_reg': R_SMID if prof else R_OFF, 'clk': [R.R_T0, R.R_T1], 'gt': [22, 24], 'twice': False, 'sibling': False, 'sm': 89,
            'inputs': inputs, 'outputs': [0, 1, 2], 'in_ptr': IN_PTR, 'section': sec[0][2], 'group_index': g, 'group_len': 19, 'groups': [g], 'sha256': sha, 'regs': 128,
            'emit': True, 'rtnn': 1, 'rounds': rounds, 'inline': 'full', 'trace': bool(trace), 'lane0': False, 'timing': True, 'fix': 3, 'sched': True, 'quad': bool(quad), 'cap': cap,
            'inner': None if dec else [inner_top, inner_bra, bssy_at, bsync_at], 'loop_top': top, 'loop_bra': loop_bra, 'K': k, 'table': False, 'stats': False, 'prof': bool(prof)}
    if dec: meta['dec'] = dm; meta['inner'] = None
    if pf: meta['pf'] = {'at': pf_at, 'n': len(prefetch_pending(pfc)), 'count': bool(pfc)}
    assert not (prof and pfc)
    if dyn:
        meta['warp'] = {'chunk_top': chunk_top, 'exits': exits, 'bssy1': bssy1_at, 'bsync1': bsync1_at, 'back_bra': back_bra}
    json.dump(meta, open(out + '.layout.json', 'w'), indent=1)
    print('built %s stage %d K %d quad %d prof %d dyn %d pf %d pfc %d dec %d sha256 %s' % (out, stage, k, quad, prof, dyn, pf, pfc, dec, sha[:12]))
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--stage', type=int, choices=[0, 1], required=True); a.add_argument('--bin', required=True); a.add_argument('--out', required=True)
    a.add_argument('--rounds', type=int, default=1000); a.add_argument('--k', type=int, default=1); a.add_argument('--quad', action='store_true'); a.add_argument('--prof', action='store_true'); a.add_argument('--dyn', action='store_true'); a.add_argument('--pf', action='store_true'); a.add_argument('--pfc', action='store_true'); a.add_argument('--dec', type=int, default=0); a.add_argument('--cap', type=int, default=64)
    x = a.parse_args()
    build(x.stage, x.bin, x.out, x.rounds, x.k, x.quad, x.prof, x.cap, x.dyn, x.pf or x.pfc, x.pfc, x.dec)

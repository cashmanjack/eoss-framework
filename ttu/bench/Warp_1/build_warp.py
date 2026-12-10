"""Warp_1: the rehosted radius search loop of FatLeaf_1 (cluster leaves, one or four candidates per iteration), with
  --dyn   persistent warps: each warp takes chunks of 32 queries from an atomic counter (address in words 10, 11 of the lane records; counter word 0 = next chunk,
          word 1 = number of chunks) until none is left. The launch can have fewer lanes than there are queries.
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
R_PC0, R_PG0, R_PC1, R_PG1, R_SMID, SR_SMID, OUT_IDS = 48, 50, 80, 88, 124, 0x43, 8   # SR_VIRTUALSMID; 64 bit pairs 48:49, 50:51, 80:81, 88:89   # --stats: candidates of this answer x 1024; --table: byte offset inside the cluster


def atomg_add(rd, ra, rb, pg):
    """@Pg ATOMG.E.ADD.STRONG.GPU PT, Rd, [Ra.64], Rb from the EoSS encoder, in the memory descriptor form with UR4 (the prologue's descriptor, as the template's loads). Writes scoreboard 2, reads under 3.
    Stall 6: a wait right after a short stall can pass before the scoreboard is set (F691)."""
    return A._b('atomg_uniform__Ra64', {'e': 1, 'op': 0, 'cop': 1, 'sz': 0, 'Pu': 'PT', 'Rd': A.R(rd), 'Ra': A.R(ra), 'input_reg_sz_32_dist': 1, 'Ra_URc': 4, 'Ra_offset': 0, 'Rb': A.R(rb), 'memdesc': 1, 'mem': 7},
                pg=(pg, 0), stall=6, wr=2, rd=3)


def shfl_lane0(rd, rs):
    """SHFL.IDX PT, Rd, Rs, RZ, 0x1f from the EoSS encoder: every lane gets lane 0's Rs. Writes scoreboard 2."""
    return A._b('shfl__RRI', {'shflmd': 0, 'Pu': 'PT', 'Rd': A.R(rd), 'Ra': A.R(rs), 'Rb': 'RZ', 'Sc': 31}, stall=6, wr=2, rd=3)


def build(stage, binpath, out, rounds, k=1, quad=False, prof=False, cap=64, dyn=False):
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
        body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
        body += [A.mov(IN_PTR, R_LANE, stall=1), A.mov(IN_PTR + 1, R_LANE + 1, stall=6)]
        for r in inputs:
            if r in PERLANE:
                body.append(field(field(field(ldg[r], 16, r), 24, IN_PTR), 40, 4 * (96 + PERLANE[r]), 24))
    else:
        wait = lambda stall=2: ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=stall)
        wptr = field(field(wide[0], 16, R_LANE), 24, R_LANE)
        body.append(A.lop3_imm(R_LN, 0, 0x1f, A.RZ, 0xC0, stall=6))                       # lane in the warp (R0 = flat lane number; the loop below reuses R0)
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
        body.append(wait(6))
    body.append(A.iadd3_imm(R_CNT, A.RZ, 0)); body.append(A.iadd3_imm(R_SES, A.RZ, 0))
    body.append(A.iadd3_imm(R_T0S, A.RZ, 0)); body.append(A.iadd3_imm(R_T1S, A.RZ, 0))
    body.append(A.iadd3_imm(R_LEFT, A.RZ, rounds))
    body.append(A.iadd3_imm(R_CUR, OUT_PTR, 4 * OUT_IDS, stall=6)); body.append(A.mov(R_CUR + 1, OUT_PTR + 1))
    if quad:
        body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))
        body += [A.mov(a + 1, R_CUR + 1, stall=6 if a == QA[-1] else 1) for a in QA]
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body += [A.mov(c, r, stall=6 if c == R.COPY_REGS[-1] else 1) for c, r in zip(R.COPY_REGS, R.RELOAD)]
    bssy1_at = None
    if dyn:
        bssy1_at = len(body); body.append(ctrl.NOP_BYTES)   # BSSY B1: the warp reconverges after the session loop, before the next chunk
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body.append(EG.isetp_p0_true(ra=90))
    top = len(body)
    body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))
    g = len(body)
    body += EG.group() if stage == 1 else [ctrl.NOP_BYTES] * 19
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body += [A.iadd3_imm(R_SES, R_SES, 1, stall=2)]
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
    bssy_at = len(body); body.append(ctrl.NOP_BYTES)
    inner_top = len(body)
    if table:   # record word 0 -> cluster id -> point pointer = R6 + id x 16K + offset
        body += [A.ldg(98, 96, 0, pg=P4, sb=2, stall=4), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
                 A.imad_imm(100, 98, 16 * k, rc=6, pg=P4, stall=6), A.iadd3(100, 100, R_OFF, pg=P4, stall=6)]
    if quad:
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
    loop_bra = len(body)
    body.append(BP.bra_back(4, 7, (top - (loop_bra + 1)) * 16))
    bsync1_at = None
    if dyn:
        bsync1_at = len(body); body.append(BP.bsync(1))
        body[bssy1_at] = BP.bssy(1, (bsync1_at + 1 - (bssy1_at + 1)) * 16)
    body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))
    outs = [(0, R_CNT), (1, R_SES), (2, R_LEFT)]
    if prof:   # end clocks after the loop (each lane when it leaves it)
        body += [BP.cs2r_clock(R_PC1), BP.cs2r_globaltimer(R_PG1), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=8)]
        outs += [(3, R_PC0), (4, R_PC1), (5, R_SMID), (6, R_PG0), (7, R_PG1)]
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
    old = BP.set_regcount(p.data, sec[0][2], 136 if dyn else 128); assert old
    p.save(out)
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
    meta = {'stage': stage, 'remap': False, 'regmap': {}, 'knn': None, 'knn_k': None, 'knn4': False, 'width': width, 'top_reg': R_SMID if prof else R_OFF, 'clk': [R.R_T0, R.R_T1], 'gt': [22, 24], 'twice': False, 'sibling': False, 'sm': 89,
            'inputs': inputs, 'outputs': [0, 1, 2], 'in_ptr': IN_PTR, 'section': sec[0][2], 'group_index': g, 'group_len': 19, 'groups': [g], 'sha256': sha, 'regs': 136 if dyn else 128,
            'emit': True, 'rtnn': 1, 'rounds': rounds, 'inline': 'full', 'trace': bool(trace), 'lane0': False, 'timing': True, 'fix': 3, 'sched': True, 'quad': bool(quad), 'cap': cap,
            'inner': [inner_top, inner_bra, bssy_at, bsync_at], 'loop_top': top, 'loop_bra': loop_bra, 'K': k, 'table': False, 'stats': False, 'prof': bool(prof)}
    if dyn:
        meta['warp'] = {'chunk_top': chunk_top, 'exits': exits, 'bssy1': bssy1_at, 'bsync1': bsync1_at, 'back_bra': back_bra}
        meta['top_reg'] = max(meta['top_reg'], 127)
    json.dump(meta, open(out + '.layout.json', 'w'), indent=1)
    print('built %s stage %d K %d quad %d prof %d dyn %d sha256 %s' % (out, stage, k, quad, prof, dyn, sha[:12]))
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--stage', type=int, choices=[0, 1], required=True); a.add_argument('--bin', required=True); a.add_argument('--out', required=True)
    a.add_argument('--rounds', type=int, default=1000); a.add_argument('--k', type=int, default=1); a.add_argument('--quad', action='store_true'); a.add_argument('--prof', action='store_true'); a.add_argument('--dyn', action='store_true'); a.add_argument('--cap', type=int, default=64)
    x = a.parse_args()
    build(x.stage, x.bin, x.out, x.rounds, x.k, x.quad, x.prof, x.cap, x.dyn)

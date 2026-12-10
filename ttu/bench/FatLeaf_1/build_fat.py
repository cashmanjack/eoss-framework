"""FatLeaf_1: the rehosted radius search loop with cluster leaves (K points per custom primitive) and, optionally, a read of the primitive record.

    build_fat.py --stage 0|1 --bin HOST --out OUT [--rounds N] [--k K] [--quad] [--table] [--stats] [--trace] [--cap C]

A copy of the --fix 3 --sched [--quad] --timing paths of ttu/rehost/build_rtnn.py (that file is not changed). With --k 1 and no --table / --stats / --trace the
output is byte for byte build_rtnn's (checked by run.py). The traversal group, the ISETP and every encoder helper are the same modules.
  implicit (default): the answer's record pointer gives the position of the run's first cluster; point pointer = table + (record address - record base) x 2K,
                      R121 = records in the run x K. No record is read. R6:R7 = table - 2K x record base (host).
  --table:            the record's word 0 (cluster id) is loaded (@P4, through R96, one load per iteration) and the point pointer = R6:R7 + id x 16K + offset in
                      the cluster. R6:R7 = the point table in cluster (Morton) order. One read per cluster when K equals the loop width (1, or 4 with --quad);
                      with K above the width the same record is read again on every iteration of its cluster.
  --stats:            candidates checked are added to the session word: R10 = sessions + 1024 x candidates.
  --trace:            22 answer registers per session to this lane's trace area (R18:R19 = its address, words 10, 11 of the lane record); rounds at most 64."""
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
R_CAND, R_OFF = 122, 123   # --stats: candidates of this answer x 1024; --table: byte offset inside the cluster


def build(stage, binpath, out, rounds, k=1, quad=False, table=False, stats=False, trace=False, cap=64):
    width = 4 if quad else 1
    assert k >= 1 and k & (k - 1) == 0 and k <= 64, '--k: a power of two up to 64'
    assert not table or k >= width, '--table: K at least the loop width'
    assert cap == 64 or 64 < cap < 1 << 20
    assert not trace or rounds <= 64, '--trace: the trace area holds 64 sessions per lane'
    CAP, OUT_WORDS, QUAD_OUT_WORDS = cap, cap + 4, cap + 8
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
    body.append(field(field(wide[0], 16, IN_PTR), 24, 255))
    body.append(A.imad_imm(R_LANE, 0, R.LANE_WORDS, stall=6))
    body.append(field(field(wide[0], 16, R_LANE), 24, R_LANE))
    body.append(A.imad_imm(4, 0, QUAD_OUT_WORDS if quad else OUT_WORDS, stall=6))
    body.append(wide[1])
    inputs = sorted(set(BP.INPUTS) | set(R.EXTRA_IN) | ({18, 19} if trace else set()))
    for r in inputs:
        if r in PERLANE: continue
        body.append(field(field(ldg[r], 16, r), 24, IN_PTR))
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body += [A.mov(IN_PTR, R_LANE, stall=1), A.mov(IN_PTR + 1, R_LANE + 1, stall=6)]
    for r in inputs:
        if r in PERLANE:
            body.append(field(field(field(ldg[r], 16, r), 24, IN_PTR), 40, 4 * (96 + PERLANE[r]), 24))
    body.append(A.iadd3_imm(R_CNT, A.RZ, 0)); body.append(A.iadd3_imm(R_SES, A.RZ, 0))
    body.append(A.iadd3_imm(R_T0S, A.RZ, 0)); body.append(A.iadd3_imm(R_T1S, A.RZ, 0))
    body.append(A.iadd3_imm(R_LEFT, A.RZ, rounds))
    body.append(A.iadd3_imm(R_CUR, OUT_PTR, 4 * 3)); body.append(A.mov(R_CUR + 1, OUT_PTR + 1))
    if quad:
        body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))
        body += [A.mov(a + 1, R_CUR + 1, stall=6 if a == QA[-1] else 1) for a in QA]
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    body += [A.mov(c, r, stall=6 if c == R.COPY_REGS[-1] else 1) for c, r in zip(R.COPY_REGS, R.RELOAD)]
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
    body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))
    outs = [(0, R_CNT), (1, R_SES), (2, R_LEFT)]
    for slot, reg in outs:
        body.append(field(stg[slot], 32, reg))
    body += [orig[ex[0]], orig[ex[0] + 1]]
    assert len(body) <= len(orig), (len(body), len(orig))
    body += [ctrl.NOP_BYTES] * (len(orig) - len(body))
    for (off, _), b in zip(ins, body):
        p.data[off:off + 16] = b
    old = BP.set_regcount(p.data, sec[0][2], 128); assert old
    p.save(out)
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
    meta = {'stage': stage, 'remap': False, 'regmap': {}, 'knn': None, 'knn_k': None, 'knn4': False, 'width': width, 'top_reg': R_OFF, 'clk': [R.R_T0, R.R_T1], 'gt': [22, 24], 'twice': False, 'sibling': False, 'sm': 89,
            'inputs': inputs, 'outputs': [0, 1, 2], 'in_ptr': IN_PTR, 'section': sec[0][2], 'group_index': g, 'group_len': 19, 'groups': [g], 'sha256': sha, 'regs': 128,
            'emit': True, 'rtnn': 1, 'rounds': rounds, 'inline': 'full', 'trace': bool(trace), 'lane0': False, 'timing': True, 'fix': 3, 'sched': True, 'quad': bool(quad), 'cap': cap,
            'inner': [inner_top, inner_bra, bssy_at, bsync_at], 'loop_top': top, 'loop_bra': loop_bra, 'K': k, 'table': bool(table), 'stats': bool(stats)}
    json.dump(meta, open(out + '.layout.json', 'w'), indent=1)
    print('built %s stage %d K %d quad %d table %d stats %d trace %d sha256 %s' % (out, stage, k, quad, table, stats, trace, sha[:12]))
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--stage', type=int, choices=[0, 1], required=True); a.add_argument('--bin', required=True); a.add_argument('--out', required=True)
    a.add_argument('--rounds', type=int, default=1000); a.add_argument('--k', type=int, default=1); a.add_argument('--quad', action='store_true'); a.add_argument('--table', action='store_true')
    a.add_argument('--stats', action='store_true'); a.add_argument('--trace', action='store_true'); a.add_argument('--cap', type=int, default=64)
    x = a.parse_args()
    build(x.stage, x.bin, x.out, x.rounds, x.k, x.quad, x.table, x.stats, x.trace, x.cap)

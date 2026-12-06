"""Build the rehosted RTNN style radius search kernel: ttu_one's body replaced by a loop of TTU sessions with an inline distance test.

    build_rtnn.py --stage 0|1 --bin HOST --out OUT [--rounds K] [--inline full|none]

Every instruction comes from the EoSS encoder (ttu/rehost/emit_group.py for the group and the ISETP, ttu/rehost/asm.py for the rest) except the nvcc
prologue, the 2 pointer set up instructions and the load / store templates of the host's own ttu_one (as in ttu/harness/setup3/build_patch.py).
No dump and no OptiX code is read. Per lane (one query per lane; record = 96 words at in + 384 B x lane):
  loop: session; wait; clock; (inline test of the candidate: tag 0x50 and hit flag 1, record pointer x 8 -> primitive index (word 0) -> point
  (float4 table at R6:R7) -> d2 = fma(dz, dz, fma(dy, dy, dx*dx)) <= r2 (R8): count, store the primitive id); pending entries test; next query from the
  returned pending entries (halves swapped), constants reloaded from the record; branch back while pending entries remain and rounds are left.
Results (slots of the lane's out record): 80..92 last answer (R3, R32, R33, R44, R45, R56..R61, R70, R71; they were at slots equal to the register until F457, which overwrote neighbour ids 16, 17, 28, 29, 40..45, 54, 55); 6 count of neighbours, 7 sessions, 8 sum of start clocks, 9 sum of end clocks
(session window: end - start), 10 first start clock, 11 end clock after the loop, 13 rounds left; 16..79 neighbour primitive ids (first 64).
Registers: R4:R5 out pointer, R92:R93 in pointer, R6:R7 points, R8 r2 (bits), R9 count, R10 sessions, R96..R108 inline temps, R109 = 1.0f (unused), R110, R111 sums,
R112:R113, R114:R115 clocks, R116:R117 neighbour cursor, R118 rounds left, R119 first clock, R120 temp. Highest R120 (declared 128).
"""
import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'harness', 'setup3'))
import build_patch as BP
from ttu.rehost import asm as A, emit_group as EG
from eoss.binary.patcher import BinaryPatcher
from eoss.binary import elf
from eoss.enc import control as ctrl

W, B, low12, field = BP.W, BP.B, BP.low12, BP.field
IN_PTR, OUT_PTR = 92, 4
EXTRA_IN = [6, 7, 8]
RELOAD = [30, 31, 34, 35, 56, 57, 58, 59, 60, 61, 62, 63, 68, 69]
LAST_ANS = [3, 32, 33, 44, 45, 56, 57, 58, 59, 60, 61, 70, 71]
R_CNT, R_SES, R_T0S, R_T1S, R_T0, R_T1, R_CUR, R_LEFT, R_C0, R_TMP, R_CNT2 = 9, 10, 110, 111, 112, 114, 116, 118, 119, 120, 121   # R121: records left in the answer's run
CAP = 64
# --quad (step 2 of results_occ.md, with --fix 3 --sched): four candidates per inner iteration. Point quads QP[k] (x, y, z, primitive id) from consecutive table entries (the table is padded by 3),
# validity of candidate k and then "hit" in predicate QH[k], one neighbour store per candidate through its own address register pair QA[k] (low word = a copy of the cursor R116, high word = R117).
# R91 = cursor step: 4, or 0 once CAP ids are stored (up to 3 ids more than CAP can be written, so the out record is 72 words).
QP, QA, QH, R_STEP, QUAD_OUT_WORDS = [72, 76, 84, 104], [40, 42, 64, 66], [1, 2, 5, 6], 91, 72
# --width 2 | 8 (2026-12-05, with --quad): the same loop with that many candidates per iteration. 2 uses the first two quads and pairs. 8 adds the point quads R128..R143 and the address pairs R144..R151
# (160 registers declared), loads all eight under P4, and runs the four hit predicates twice: entries 0..3, their stores, then entries 4..7, their stores. Out record cap + 12 words (up to 7 ids past CAP).
QP8, QA8, OCT_OUT_EXTRA, OCT_REGS = [128, 132, 136, 140], [144, 146, 148, 150], 12, 160
# Fixes of F542 (cumulative, --fix N). 1: the RELOAD words are copied once into unused registers and moved back each session (no global loads in the loop).
# 2: the point table is indexed by record (host --recpts): one 16 byte cached load per candidate, (x, y, z, primitive id), no record load.
# 3: (host --compact, timing builds) one constant record shared by all lanes at in + 0, then 12 words per lane (PERLANE); out record 68 words: 0 count, 1 sessions, 2 rounds left, 3..66 neighbour ids.
COPY_REGS = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 36, 37, 38, 39]      # not touched by the TTU group or the rest of this kernel
PERLANE = {12: 0, 52: 0, 82: 1, 56: 1, 83: 2, 57: 2, 3: 3, 33: 4, 44: 5, 45: 6, 59: 7, 60: 8, 61: 9}   # register -> word of the lane's 12 word record
LANE_WORDS, OUT_WORDS, R_LANE = 12, 68, 94                                  # R94:R95 = this lane's input record (fix 3)
# --knn (with --fix 3 --sched): a 16 entry sorted heap per lane in registers, no radius test. H_D[0..15] distances (ascending, as float bits), H_ID[0..15] primitive ids.
# Insert without branches or predicates other than the candidate's P4, from entry 15 down: m(i) = all ones if new < d[i], else zero; d[i] = m(i-1) ? d[i-1] : (m(i) ? new : d[i]),
# the same for ids (m(i) monotone because the heap is sorted; ties keep the earlier entry first, as the program's bubble insert). m(i) = (new - d[i]) >> 31 on the bit
# patterns: distances are never negative, so unsigned bit order is float order and the difference fits a signed word. (FSET writes 1.0, not a mask: stage 0 caught it.)
# Three mask registers rotate: m(i-2) is computed while entry i is written, before d[i-2] changes. Every dependent pair is at least 7 cycles apart.
# 'dist' keeps the load and distance and drops the insert (a build with parts removed). Out record: 0 offered count, 1 sessions, 2 rounds left, 3..18 ids, 19..34 distances.
H_K, H_D, H_ID, H_M, KNN_REGS, FLT_MAX_BITS = 16, 128, 144, (160, 161, 162), 168, 0x7f7fffff


def set_knn_k(k):
    """--knn-k K (2026-12-06, Jack approved the checker change for it): a K entry heap. Distances R128..R(127+K), ids R(128+K).., three masks R(128+2K).., declared registers 2K+136 (K 16: the layout above, byte identical builds).
    K above 16 stores the ids only (the out record has fewer than 96 store slots): the host recomputes the distances and drops entries beyond the radius."""
    global H_K, H_D, H_ID, H_M, KNN_REGS
    assert 1 <= k <= 61, 'knn-k 1..61'
    H_K, H_D, H_ID, H_M, KNN_REGS = k, 128, 128 + k, (128 + 2 * k, 129 + 2 * k, 130 + 2 * k), 136 + 2 * k


def pred_bits(b, p, neg=0):
    return B(W(b) & ~(0xf << 12) | (p << 12) | (neg << 15))


TRACE_REGS = [2, 3, 30, 31, 32, 33, 34, 35, 44, 45, 56, 57, 58, 59, 60, 61, 62, 63, 68, 69, 70, 71]   # answer registers stored per session by --trace (R18:R19 = this lane's absolute trace address, 128 bytes per session)


def lop3_sel(rd, mask, new, old, stall, p=4):
    """@Pp LOP3 Rd = mask ? new : old (truth table 0xCA)."""
    return pred_bits(BP.lop3(rd, mask, new, old, 0xCA, stall), p)


def knn_insert(dreg=108, idreg=107, p=4):
    """The heap insert of one candidate: distance bits in R<dreg>, id in R<idreg>, every instruction guarded @P<p>."""
    P4 = (p, 0); m = lambda i: H_M[i % 3]
    sel = lambda rd, mask, new, old, stall: lop3_sel(rd, mask, new, old, stall, p)
    L = H_K - 1
    out = [A.isub(m(L), dreg, H_D + L, pg=P4, stall=1), A.isub(m(L - 1), dreg, H_D + L - 1, pg=P4, stall=7),
           A.sar_s32(m(L), m(L), 31, pg=P4, stall=1), A.sar_s32(m(L - 1), m(L - 1), 31, pg=P4, stall=7)]
    for i in range(L, 0, -1):
        if i >= 2: out.append(A.isub(m(i - 2), dreg, H_D + i - 2, pg=P4, stall=1))   # reads d[i-2] before it changes; m(i-2) shares the register of m(i+1), already used
        out += [sel(H_D + i, m(i), dreg, H_D + i, 1), sel(H_ID + i, m(i), idreg, H_ID + i, 7),
                sel(H_D + i, m(i - 1), H_D + i - 1, H_D + i, 1), sel(H_ID + i, m(i - 1), H_ID + i - 1, H_ID + i, 1)]
        if i >= 2: out.append(A.sar_s32(m(i - 2), m(i - 2), 31, pg=P4, stall=1))
    out += [ctrl.write_control(ctrl.NOP_BYTES, stall=7), sel(H_D, m(0), dreg, H_D, 1), sel(H_ID, m(0), idreg, H_ID, 7)]
    return out


def build(stage, binpath, out, rounds, inline='full', debug=False, trace=False, lane0=False, timing=False, fix=0, sched=False, quad=False, cap=64, knn=None, knn4=False, width=4):
    assert width in (2, 4, 8) and (width == 4 or quad), '--width: with --quad'
    assert not knn4 or knn == 'full', '--knn4: with --knn full'
    assert not knn4 or H_K == 16, '--knn4 is written for K 16'
    assert knn is None or (knn in ('full', 'dist') and fix == 3 and sched and not quad), '--knn: with --fix 3 --sched, no --quad'
    assert cap == 64 or (fix == 3 and 64 < cap < 1 << 20), '--cap: with --fix 3'
    CAP, OUT_WORDS, QUAD_OUT_WORDS = cap, cap + 4, cap + (OCT_OUT_EXTRA if width == 8 else 8)   # out record: 0 count, 1 sessions, 2 rounds left, 3.. neighbour ids (host --cap N)
    assert not quad or (fix == 3 and sched), '--quad: with --fix 3 --sched'
    assert not sched or (fix >= 2 and (inline == 'full' or (knn and inline == 'none'))), '--sched: the rescheduled inner loop of the record table test (fix 2 or 3); a knn build without the inner loop may pass none'
    assert fix in (0, 1, 2, 3) and (not fix or (inline in ('full', 'none') and not trace and not debug and not lane0)) and (fix < 3 or timing), 'fix N: full inline test, no trace/debug/lane0; fix 3 timing builds only'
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
    if fix < 3:
        body.append(field(wide[0], 16, IN_PTR)); body.append(wide[1])                # in pointer -> R92:R93, out pointer -> R4:R5
    else:   # R0 = lane number (template prologue). R92:R93 = in (the shared constant record); R94:R95 = in + 4 x 12 x lane; R4:R5 = out + 4 x 68 x lane
        body.append(field(field(wide[0], 16, IN_PTR), 24, 255))
        body.append(A.imad_imm(R_LANE, 0, LANE_WORDS, stall=6))
        body.append(field(field(wide[0], 16, R_LANE), 24, R_LANE))
        body.append(A.imad_imm(4, 0, QUAD_OUT_WORDS if quad else OUT_WORDS, stall=6))
        body.append(wide[1])
    if lane0:   # only lane 0 of the warp runs (R3 serial test): S2R SR_TID.X, wait, ISETP.NE P1 = tid != 0, @P1 EXIT; before any load and any TTU instruction
        body += [ctrl.write_control(BP.s2r_sr(R_TMP, 0x21), stall=8), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2), BP.isetp_ne(1, R_TMP, 255, 13, 0), BP.exit_if(1, 7)]
    inputs = sorted(set(BP.INPUTS) | set(EXTRA_IN) | ({18, 19} if trace else set()))   # R18:R19 = the lane's trace offset (--trace)
    for r in inputs:
        if fix == 3 and r in PERLANE: continue
        body.append(field(field(ldg[r], 16, r), 24, IN_PTR))
    if fix == 3:
        body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))   # the constant loads have read R92
        body += [A.mov(IN_PTR, R_LANE, stall=1), A.mov(IN_PTR + 1, R_LANE + 1, stall=6)]
        for r in inputs:
            if r in PERLANE:
                body.append(field(field(field(ldg[r], 16, r), 24, IN_PTR), 40, 4 * (96 + PERLANE[r]), 24))
    body.append(A.iadd3_imm(R_CNT, A.RZ, 0)); body.append(A.iadd3_imm(R_SES, A.RZ, 0))
    body.append(A.iadd3_imm(R_T0S, A.RZ, 0)); body.append(A.iadd3_imm(R_T1S, A.RZ, 0))
    body.append(A.iadd3_imm(R_LEFT, A.RZ, rounds))
    body.append(A.iadd3_imm(R_CUR, OUT_PTR, 4 * (3 if fix == 3 else 16))); body.append(A.mov(R_CUR + 1, OUT_PTR + 1))     # neighbour cursor = out + 64 (the host checks that no 4 GB boundary is crossed)
    if knn:   # empty heap: ids none, distances FLT_MAX (as the program's)
        body += [A.iadd3_imm(H_D + i, A.RZ, FLT_MAX_BITS, stall=1) for i in range(H_K)] + [A.iadd3_imm(H_ID + i, A.RZ, 0xffffffff, stall=7 if i == H_K - 1 else 1) for i in range(H_K)]
    if quad:
        body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))   # R117 was written by the instruction just above: without this wait the copies read the old value (stage 0 memory fault, 2026-12-04)
        qa_all = QA[:width] if width < 8 else QA + QA8
        body += [A.mov(a + 1, R_CUR + 1, stall=6 if a == qa_all[-1] else 1) for a in qa_all]   # high words of the four store address pairs
    if not timing:
        body.append(BP.cs2r_clock(R_T0))
        body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))                  # the clock pair is written
        body.append(A.mov(R_C0, R_T0, stall=6))
    if fix:   # the copies, after their own wait for the loads; before the checked wait NOP and ISETP
        body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
        body += [A.mov(c, r, stall=6 if c == COPY_REGS[-1] else 1) for c, r in zip(COPY_REGS, RELOAD)]
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))      # loads done
    body.append(EG.isetp_p0_true(ra=90))
    top = len(body)
    body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=15))                  # P0 ready; the loop branches back to this NOP (BITTU's probe sits after it)
    g = len(body)
    body += EG.group() if stage == 1 else [ctrl.NOP_BYTES] * 19
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))      # session closed, results here
    if not timing:
        body.append(ctrl.write_control(BP.cs2r_clock(R_T1), stall=8))             # the clock pair needs a few cycles before it is read
        body += [A.iadd3(R_T0S, R_T0S, R_T0, stall=2), A.iadd3(R_T1S, R_T1S, R_T1, stall=2)]
    body += [A.iadd3_imm(R_SES, R_SES, 1, stall=2)]
    if trace:   # the answer registers of this session, before anything modifies them; then a wait until the stores have read them and R18
        for k, reg in enumerate(TRACE_REGS):
            body.append(field(field(field(stg[3], 24, 18), 32, reg), 40, 4 * k, 24))
        body += [ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2), A.iadd3_imm(18, 18, 128, stall=6)]
    LEVELS = ['none', 'rec', 'pts', 'math', 'full']; lv = LEVELS.index(inline)
    P4, P5, P6 = (4, 0), (5, 0), (6, 0)
    inner = None
    if lv == 4:
        # candidate answer: tag 0x50 and hit flag 1; the answer stands for COUNT consecutive 8 byte records (R33 bits 5:0) starting at the pointer (R45:R44 x 8) (F451)
        body += [A.shr_u32(98, 33, 25, stall=6), A.isetp_imm(4, 'EQ', 98, 0x50, stall=13), A.isetp_reg(4, 'NE', 3, A.RZ, pp=4, stall=13),
                 A.imad_imm(96, 44, 8, stall=4), A.shl64_hi(97, 44, 3, 45, stall=6), BP.lop3_abs_imm(4, R_CNT2, 33, 0x3f, 6)]
        if fix >= 2:   # point pointer = 2 x record address (low word) + R6 (host: table - 2 x record table), high word R7
            body += [A.imad_imm(100, 96, 2, rc=6, pg=P4, stall=6), A.mov(101, 7, pg=P4, stall=6)]
        bssy_at = len(body); body.append(ctrl.NOP_BYTES)            # BSSY B0, after the loop (patched below): the warp reconverges before the next session
        inner_top = len(body)
        if quad:
            P_ = QP[:width] if width < 8 else QP + QP8
            A_ = QA[:width] if width < 8 else QA + QA8
            H_ = QH[:min(width, 4)]
            ld = lambda k: (int.from_bytes(A.ldg(P_[k], 100, 16 * k, pg=P4, sb=2, stall=1), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little')
            body += [ld(k) for k in range(width)]
            cmps = [A.isetp_imm(H_[k], 'GT', R_CNT2, k, pp=4, stall=13 if k == len(H_) - 1 else 1) for k in range(1, len(H_))]
            body += [A.isetp_imm(1, 'GE', R_CNT, CAP, pp=4, stall=1), A.iadd3_imm(R_STEP, A.RZ, 4, pg=P4, stall=1), A.isetp_imm(3, 'GT', R_CNT2, width, pp=4, stall=1)] + cmps + [
                     A.iadd3_imm(R_STEP, A.RZ, 0, pg=(1, 0), stall=4)]
            if width < 8: body.append(A.iadd3_imm(R_CNT2, R_CNT2, (-width) & 0xffffffff, pg=P4, stall=2))
            body += [A.isetp_reg(H_[0], 'EQ', A.RZ, A.RZ, pp=4, stall=1),                              # the first candidate of a run always exists
                     ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2)]
            body += [A.fadd_neg(p + a, p + a, q, pg=P4, stall=1) for p in P_ for a, q in enumerate((82, 83, 12))]
            body += [A.fmul(p, p, p, pg=P4, stall=2) for p in P_]
            body += [A.ffma(p, p + 1, p + 1, p, pg=P4, stall=2) for p in P_]
            body += [A.ffma(p, p + 2, p + 2, p, pg=P4, stall=5 if p == P_[-1] else 2) for p in P_]
            def stores(first, n):
                out_ = []
                for k in range(n):
                    h = (H_[k], 0); a_, p_ = A_[first + k], P_[first + k]
                    out_ += [A.mov(a_, R_CUR, stall=2), A.iadd3(R_CUR, R_CUR, R_STEP, pg=h, stall=2), A.iadd3_imm(R_CNT, R_CNT, 1, pg=h, stall=2),
                             pred_bits(field(field(field(stg[3], 24, a_), 32, p_ + 3), 40, 0, 24), H_[k])]
                return out_
            body += [A.fsetp_le(H_[k], P_[k], 8, pp=H_[k], stall=13 if k == len(H_) - 1 else 1) for k in range(len(H_))]
            body += stores(0, len(H_))
            if width == 8:   # entries 4..7: do they exist (R_CNT2 not yet reduced), then the same test and stores with the same four predicates
                body += [A.isetp_imm(H_[k], 'GT', R_CNT2, 4 + k, pp=4, stall=13 if k == 3 else 1) for k in range(4)]
                body += [A.fsetp_le(H_[k], P_[4 + k], 8, pp=H_[k], stall=13 if k == 3 else 1) for k in range(4)]
                body += stores(4, 4)
            body += [ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2)]
            if width == 8: body.append(A.iadd3_imm(R_CNT2, R_CNT2, (-width) & 0xffffffff, pg=P4, stall=2))
            body += [A.iadd3_imm(100, 100, 16 * width, pg=P4, stall=1)]
        elif knn4:   # --knn4 (2026-12-05): up to four candidates per iteration. QH[k] = candidate k exists; its load and its whole insert are guarded by it. The four distances are computed
            # side by side (as --quad), then the four inserts run one after another in table order (the same order, so ties come out as in the one candidate loop).
            body += [A.isetp_reg(QH[0], 'EQ', A.RZ, A.RZ, pp=4, stall=1), A.isetp_imm(QH[1], 'GT', R_CNT2, 1, pp=4, stall=1), A.isetp_imm(QH[2], 'GT', R_CNT2, 2, pp=4, stall=1),
                     A.isetp_imm(QH[3], 'GT', R_CNT2, 3, pp=4, stall=1), A.isetp_imm(3, 'GT', R_CNT2, 4, pp=4, stall=13)]
            body += [(int.from_bytes(A.ldg(QP[k], 100, 16 * k, pg=(QH[k], 0), sb=2, stall=4 if k == 3 else 1), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little') for k in range(4)]
            body += [A.iadd3_imm(R_CNT, R_CNT, 1, pg=(h, 0), stall=6) for h in QH]   # each reads the one before
            body += [A.iadd3_imm(R_CNT2, R_CNT2, 0xfffffffc, pg=P4, stall=2), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),   # the loads
                     A.iadd3_imm(100, 100, 64, pg=P4, stall=1)]
            body += [A.fadd_neg(q + a, q + a, o, pg=(QH[k], 0), stall=1) for k, q in enumerate(QP) for a, o in enumerate((82, 83, 12))]
            body += [A.fmul(q, q, q, pg=(QH[k], 0), stall=2) for k, q in enumerate(QP)]
            body += [A.ffma(q, q + 1, q + 1, q, pg=(QH[k], 0), stall=2) for k, q in enumerate(QP)]
            body += [A.ffma(q, q + 2, q + 2, q, pg=(QH[k], 0), stall=7 if k == 3 else 2) for k, q in enumerate(QP)]
            for k, q in enumerate(QP):
                body += knn_insert(q, q + 3, QH[k])
        elif knn:
            ld4 = (int.from_bytes(A.ldg(104, 100, 0, pg=P4, sb=2, stall=1), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little')
            body += [ld4,
                     A.iadd3_imm(R_CNT2, R_CNT2, 0xffffffff, pg=P4, stall=4), A.isetp_reg(3, 'NE', R_CNT2, A.RZ, pp=4, stall=1), A.iadd3_imm(R_CNT, R_CNT, 1, pg=P4, stall=1),
                     ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),                      # the load
                     A.iadd3_imm(100, 100, 16, pg=P4, stall=1),
                     A.fadd_neg(102, 104, 82, pg=P4, stall=1), A.fadd_neg(103, 105, 83, pg=P4, stall=1), A.fadd_neg(109, 106, 12, pg=P4, stall=2),
                     A.fmul(108, 102, 102, pg=P4, stall=4), A.ffma(108, 103, 103, 108, pg=P4, stall=4), A.ffma(108, 109, 109, 108, pg=P4, stall=7)]
            if knn == 'full': body += knn_insert()
        elif sched:   # step 1 of results_occ.md: the same instructions as below, stalls from nvcc's schedule of this sequence (FP chain 4, 5 before the predicate set, 13 from a predicate to a guarded
            # instruction), independent work moved into the gaps. P6 (store allowed: count < CAP) is computed first and ANDed into the second compare.
            ld4 = (int.from_bytes(A.ldg(104, 100, 0, pg=P4, sb=2, stall=1), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little')
            body += [ld4,
                     A.isetp_imm(6, 'LT', R_CNT, CAP, pp=4, stall=1),
                     A.iadd3_imm(R_CNT2, R_CNT2, 0xffffffff, pg=P4, stall=4), A.isetp_reg(3, 'NE', R_CNT2, A.RZ, pp=4, stall=1),
                     ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),                      # the load (issued 7 cycles before)
                     A.fadd_neg(102, 104, 82, pg=P4, stall=1), A.fadd_neg(103, 105, 83, pg=P4, stall=1), A.fadd_neg(109, 106, 12, pg=P4, stall=2),
                     A.fmul(108, 102, 102, pg=P4, stall=4), A.ffma(108, 103, 103, 108, pg=P4, stall=4), A.ffma(108, 109, 109, 108, pg=P4, stall=5),
                     A.fsetp_le(5, 108, 8, pp=4, stall=1), A.fsetp_le(6, 108, 8, pp=6, stall=13)]
        elif fix >= 2:
            ld4 = (int.from_bytes(A.ldg(104, 100, 0, pg=P4, sb=2, stall=4), 'little') & ~(7 << 73) | (6 << 73)).to_bytes(16, 'little')   # LDG.E.128.STRONG.SM R104..R107
            body += [ld4, ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
                     A.fadd_neg(102, 104, 82, pg=P4, stall=2), A.fadd_neg(103, 105, 83, pg=P4, stall=2), A.fadd_neg(109, 106, 12, pg=P4, stall=6),
                     A.fmul(108, 102, 102, pg=P4, stall=6), A.ffma(108, 103, 103, 108, pg=P4, stall=6), A.ffma(108, 109, 109, 108, pg=P4, stall=6),
                     A.fsetp_le(5, 108, 8, pp=4, stall=13), A.isetp_imm(6, 'LT', R_CNT, CAP, pp=5, stall=13)]
        else:
          body += [A.ldg(98, 96, 0, pg=P4, sb=2, stall=4), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
                 A.imad_imm(100, 98, 16, rc=6, pg=P4, stall=6), A.mov(101, 7, pg=P4, stall=6),
                 A.ldg(102, 100, 0, pg=P4, sb=2), A.ldg(103, 100, 4, pg=P4, sb=2), A.ldg(104, 100, 8, pg=P4, sb=2, stall=4), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
                 A.fadd_neg(105, 102, 82, pg=P4, stall=2), A.fadd_neg(106, 103, 83, pg=P4, stall=2), A.fadd_neg(107, 104, 12, pg=P4, stall=6),
                 A.fmul(108, 105, 105, pg=P4, stall=6), A.ffma(108, 106, 106, 108, pg=P4, stall=6), A.ffma(108, 107, 107, 108, pg=P4, stall=6),
                 A.fsetp_le(5, 108, 8, pp=4, stall=13), A.isetp_imm(6, 'LT', R_CNT, CAP, pp=5, stall=13)]
        st = field(field(field(stg[3], 24, R_CUR), 32, 107 if fix >= 2 else 98), 40, 0, 24)
        if quad or knn:
            pass
        elif sched:   # the store keeps its 4 cycles and the wait on all barriers (it reads R116 and R107 late); then the pointer first (the next load needs it)
            body += [pred_bits(st, 6), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2),
                     A.iadd3_imm(100, 100, 16, pg=P4, stall=1), A.iadd3_imm(R_CUR, R_CUR, 4, pg=P6, stall=1), A.iadd3_imm(R_CNT, R_CNT, 1, pg=P5, stall=1)]
        else:
            body += [pred_bits(st, 6), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2), A.iadd3_imm(R_CUR, R_CUR, 4, pg=P6, stall=4), A.iadd3_imm(R_CNT, R_CNT, 1, pg=P5, stall=4),
                     A.iadd3_imm(100, 100, 16, pg=P4, stall=4) if fix >= 2 else A.iadd3_imm(96, 96, 8, pg=P4, stall=4), A.iadd3_imm(R_CNT2, R_CNT2, 0xffffffff, pg=P4, stall=6), A.isetp_reg(3, 'NE', R_CNT2, A.RZ, pp=4, stall=13)]
        inner_bra = len(body); body.append(BP.bra_back(3, 7, (inner_top - (inner_bra + 1)) * 16))
        bsync_at = len(body); body.append(BP.bsync(0))
        body[bssy_at] = BP.bssy(0, (bsync_at + 1 - (bssy_at + 1)) * 16)
        inner = (inner_top, inner_bra, bssy_at, bsync_at)
    if lv in (1, 2, 3):   # debug levels (not run on a TTU build)
        body += [A.shr_u32(98, 33, 25, stall=6), A.isetp_imm(4, 'EQ', 98, 0x50, stall=13), A.isetp_reg(4, 'NE', 3, A.RZ, pp=4, stall=13),
                 A.imad_imm(96, 44, 8, stall=4), A.shl64_hi(97, 44, 3, 45, stall=6), A.ldg(98, 96, 0, pg=P4, sb=2, stall=4), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2)]
    if lv in (2, 3):
        body += [A.imad_imm(100, 98, 16, rc=6, pg=P4, stall=6), A.mov(101, 7, pg=P4, stall=6),
                 A.ldg(102, 100, 0, pg=P4, sb=2), A.ldg(103, 100, 4, pg=P4, sb=2), A.ldg(104, 100, 8, pg=P4, sb=2, stall=4), ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2)]
    if lv == 3:
        body += [A.fadd_neg(105, 102, 82, pg=P4, stall=2), A.fadd_neg(106, 103, 83, pg=P4, stall=2), A.fadd_neg(107, 104, 12, pg=P4, stall=6),
                 A.fmul(108, 105, 105, pg=P4, stall=6), A.ffma(108, 106, 106, 108, pg=P4, stall=6), A.ffma(108, 107, 107, 108, pg=P4, stall=6),
                 A.fsetp_le(5, 108, 8, pp=4, stall=13), A.isetp_imm(6, 'LT', R_CNT, CAP, pp=5, stall=13)]
    # pending entries and rounds
    body += [BP.lop3(R_TMP, 56, 57, 58, 0xfe, 6), BP.lop3(R_TMP, R_TMP, 59, 60, 0xfe, 6), BP.lop3(R_TMP, R_TMP, 61, 70, 0xfe, 6), BP.lop3(0, R_TMP, 71, 255, 0xfc, 6, pu=2),
             A.iadd3_imm(R_LEFT, R_LEFT, 0xffffffff, stall=6), A.isetp_reg(4, 'NE', R_LEFT, A.RZ, pp=2, stall=13)]     # P2 = pending, P4 = pending and rounds left
    for d, s in ((2, 70), (3, 71), (70, 56), (71, 57), (32, 58), (33, 59), (44, 60), (45, 61)):
        body.append(A.mov(d, s, pg=(4, 0), stall=1))
    # the previous answer's 0x380 low words (R62:R63) become the next query's 0x100 high pair (R54:R55), as OptiX's loop does: R54 = R62, R55 = (R55 & 0x7C000000) | (R63 & ~0x7C000000)
    body += [A.mov(54, 62, pg=(4, 0), stall=1), A.lop3_imm(55, 55, 0x7C000000, 63, 0xE2, pg=(4, 0), stall=6)]
    if fix:
        body += [A.mov(r, c, pg=(4, 0), stall=6 if r == RELOAD[-1] else 1) for c, r in zip(COPY_REGS, RELOAD)]
    else:
        for r in RELOAD:
            body.append(A.ldg(r, IN_PTR, 4 * r, pg=(4, 0), sb=2, stall=4 if r == RELOAD[-1] else 1))
    body.append(ctrl.write_control(ctrl.NOP_BYTES, wt_bar=0x3f, stall=2))
    if not timing: body.append(ctrl.write_control(BP.cs2r_clock(R_T0), stall=8))
    loop_bra = len(body)
    body.append(BP.bra_back(4, 7, (top - (loop_bra + 1)) * 16))                  # @P4 BRA top
    if not timing: body.append(ctrl.write_control(BP.cs2r_clock(R_T1), stall=8))
    body.append(ctrl.write_control(ctrl.NOP_BYTES, stall=6))
    outs = [(80 + k, r) for k, r in enumerate(LAST_ANS)] + [(6, R_CNT), (7, R_SES), (8, R_T0S), (9, R_T1S), (10, R_C0), (11, R_T1), (13, R_LEFT)]
    if timing: outs = [(6, R_CNT), (7, R_SES), (13, R_LEFT)]   # timing build: no clocks, no last answer words
    if fix == 3: outs = [(0, R_CNT), (1, R_SES), (2, R_LEFT)]
    if knn: outs += [(3 + i, H_ID + i) for i in range(H_K)] + ([(3 + H_K + i, H_D + i) for i in range(H_K)] if H_K == 16 else [])   # K 16: ids at 3..18, distances at 19..34 (as always); K != 16: ids only
    for slot, reg in outs:
        body.append(field(stg[slot], 32, reg))
    if debug:   # DEBUG ONLY (fails check_seq L4, never run on a TTU build): the inline temporaries to slots 20 ..
        for k, reg in enumerate((96, 97, 98, 100, 101, 102, 103, 104, 105, 106, 107, 108)):
            body.append(field(stg[20 + k], 32, reg))
    body += [orig[ex[0]], orig[ex[0] + 1]]
    assert len(body) <= len(orig), (len(body), len(orig))
    body += [ctrl.NOP_BYTES] * (len(orig) - len(body))
    for (off, _), b in zip(ins, body):
        p.data[off:off + 16] = b
    nregs = KNN_REGS if knn else OCT_REGS if width == 8 else 128
    old = BP.set_regcount(p.data, sec[0][2], nregs); assert old
    p.save(out)
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
    meta = {'stage': stage, 'remap': False, 'regmap': {}, 'knn': knn, 'knn_k': H_K if knn else None, 'knn4': bool(knn4), 'width': width if quad else 1, 'top_reg': H_M[2] if knn else QA8[-1] + 1 if width == 8 else R_CNT2, 'clk': [R_T0, R_T1], 'gt': [22, 24], 'twice': False, 'sibling': False, 'sm': 89, 'inputs': inputs,
            'outputs': sorted(set(s for s, _ in outs)), 'in_ptr': IN_PTR, 'section': sec[0][2], 'group_index': g, 'group_len': 19, 'groups': [g], 'sha256': sha, 'regs': nregs,
            'emit': True, 'rtnn': 1, 'rounds': rounds, 'inline': inline, 'trace': bool(trace), 'lane0': bool(lane0), 'timing': bool(timing), 'fix': fix, 'sched': bool(sched), 'quad': bool(quad), 'cap': cap, 'inner': list(inner) if inner else None, 'loop_top': top, 'loop_bra': loop_bra}
    json.dump(meta, open(out + '.layout.json', 'w'), indent=1)
    print('built %s stage %d: %d instructions of %d slots, group at %d, loop top %d, bra %d, sha256 %s' % (out, stage, loop_bra + 1 + len(outs) + 5, len(orig), g, top, loop_bra, sha))
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--stage', type=int, choices=[0, 1], required=True); a.add_argument('--bin', required=True); a.add_argument('--out', required=True)
    a.add_argument('--rounds', type=int, default=100); a.add_argument('--debug', action='store_true'); a.add_argument('--trace', action='store_true'); a.add_argument('--lane0', action='store_true'); a.add_argument('--timing', action='store_true'); a.add_argument('--fix', type=int, default=0); a.add_argument('--sched', action='store_true'); a.add_argument('--quad', action='store_true'); a.add_argument('--cap', type=int, default=64); a.add_argument('--inline', choices=['full', 'none', 'rec', 'pts', 'math'], default='full'); a.add_argument('--knn', choices=['full', 'dist']); a.add_argument('--knn4', action='store_true'); a.add_argument('--width', type=int, default=4, choices=[2, 4, 8])
    a.add_argument('--knn-k', type=int, default=16, help='heap entries of --knn (default 16; above 16 the out record holds the ids only)')
    x = a.parse_args(); set_knn_k(x.knn_k)
    build(x.stage, x.bin, x.out, x.rounds, x.inline, x.debug, x.trace, x.lane0, x.timing, x.fix, x.sched, x.quad, x.cap, x.knn, x.knn4, x.width)

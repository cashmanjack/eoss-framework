# TTUCCTL: where it appears, the rate test (proposed, not run), a stale after refit test (proposed, not run)

2026-12-02, triton. Words only.

## Offline: TTUCCTL in dumped OptiX code
Every .bin and .cubin file under our private notes (625 files) was scanned for the exact TTUCCTL encoding of the EoSS encoder (every bit except predicate and scheduling control, 8 byte alignment). No match. The same strict scan for TTUMACROFUSE (any count) finds it in every traversal code dump (SM89 GAS and IAS pipeline dumps, the 580.196.11 dump, the SM120 dumps, the pipeline dumps of the application studies), so the files do hold TTU code. The OptiX disk cache on triton shows neither. Limit: all our dumps are traversal (pipeline) code. We have never dumped the acceleration structure build, update (refit) or compaction kernels, so nothing is said about them. An earlier opcode only scan hits many data files by chance and must not be used.

## Test A: TTUCCTL on the sibling against a non RT kernel (approved and run 2026-12-02, Finding 511)
Why it needed approval: it needs a new instruction shape (TTUCCTL repeated by a warp with no TTUOPEN) and a new check_seq rule. The project rule is never to run TTU instructions alone; the single TTUCCTL without a session of Finding 161 was approved for that form only.
Form: own encoder TTUCCTL.IVALL, as Finding 161, then 4 stall 15 NOPs and a nanosleep, in a counted loop (no flag, no unbounded loop), one warp on SM 1 (sibling) or SM 2 (control), no other TTU instruction in the kernel. Victim on SM 0: the lat and l1 victims of T4 (chunk time and probe hit fraction).
Order: stage 0 (NOP in place of TTUCCTL), then 1 iteration, then periods of about 100, 10 and 1 microseconds and back to back, each under timeout 30, stop at the first fault.
Prediction: the sibling arm lowers the victim's L1 hit fraction as the rate rises (an l1 victim with a 32 KB window refills it after each invalidate), the control arm does not. Low confidence: Finding 161 shows a sibling TTUCCTL clears node state, not that it clears the sibling's ordinary L1 data.
Rule: TTUCCTL on the sibling affects non RT work if at any rate the victim's chunk time ratio is at least 1.10 or its hit fraction drops by at least 0.05, while the control stays within 1.05 and 0.02.

## Test B: stale data after a refit (proposed, not designed in code)
Question: after the vertex data of a GAS changes, can a traversal still answer from the old data held in the TPC's node state?
Form: one TTU warp, the validated two session sequence on a one triangle GAS, same ray. Between the sessions a plain CUDA block on another SM overwrites only our own triangle's vertex coordinates so the ray misses (staying inside the node's box, so the tree stays valid), then signals. Arms: no write (control); write from another TPC; write from the sibling; write from the TTU's own SM; each with and without one TTUCCTL between the sessions (the Finding 162 form). A second pass replaces the direct write with an OptiX update build, if it can run beside our kernel (Finding 87 says an OptiX launch does not start beside a compute kernel, so it may not).
Reading: second session still hits = stale. Misses = fresh.
Prediction: stale without TTUCCTL when the writer is another SM and the node state is still warm; fresh with TTUCCTL; fresh in a separate launch. Rule: stale is shown if at least 9 of 10 launches of an arm return the old hit and the no write control and the TTUCCTL arm behave as expected.
Needs: a new harness path (and own encoder versions of the two session build), so approval too.

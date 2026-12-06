# DAGs and cycles in the traversal structure: edits, predictions and run plan (2026-12-06, triton; PREPARATION ONLY, nothing here has run on a GPU)
Status: waiting for Jack's go ahead after telling ECN. No TTU instruction runs before that. Nothing below needs a new TTU sequence type: it uses the checked loop kernel (light `new` build, OptiX group copy) on a tree whose node words were edited by the host.

## What is edited (all on the GAS bytes OptiX built; node = 128 bytes, format in the private notes, tool ttu/bench/Dag_1/edit.py)
A node's word at +0x1c is the offset, in nodes, from that node to its first internal child; internal children are contiguous. Its word at +0x10 is the byte offset to its leaf base. Each edit changes one such word (one int32).
| edit | what changes | structure after |
|---|---|---|
| share | node P2's +0x1c made equal to what reaches P1's first internal child (P1, P2 at the same depth, neither an ancestor of the other, same number of internal children, neighbours along x) | one set of child nodes has two parents: a DAG (the child boxes stored in P2's slots are P2's own, the shared nodes' slot boxes are P1's region) |
| share_leaf | node P2 (leaf slots only) gets P1's leaf base | two nodes read the same leaf blocks (triangles) |
| cycle_parent | a node N with exactly one internal child gets its parent as that child | N's child is N's parent: a loop of length 2 |
| cycle_root | the same node gets the root as its child | a loop back to the root |
| cycle_self | the same node gets itself as its child | a loop of length 1 |
The tool picks nodes from a dump, prints them with the poke list, and walks any ray on the edited copy on the CPU with a visit cap (CPU only, private output). Dry run on a test dump: share changed 181 offered leaf slots to 166 (8 duplicates), every cycle edit hits the visit cap of 2,000 nodes.

## Harness change needed (host only, to be built and gated after the go ahead; stage 0 first)
setup3 `--poke FILE`: after the OptiX reference launch (never launch OptiX on an edited tree: a cycle would hang its traversal too) and before the TTU launch, cudaMemcpy each poked int32 into the device GAS; then read the nodes back and compare with the CPU edited copy; refuse otherwise. Scene: soup:20000 (3D, about 4 levels, boxes overlap in all axes) so a +x ray crosses both P1 and P2 regions (a flat grid cannot show duplicates: its leaf boxes are flat in z).

## Predictions (written now; the numbers for each ray are computed by the CPU walk on the dumped tree and committed before any TTU run)
General: stage 0 builds (no TTU) with --poke must print the read back equal. With no edit the result equals OptiX on every ray (control, before every edited run).
**share (DAG).**
- D1: no fault, no hang: the unit follows pointers, a DAG has no loop. (80)
- D2: rays that enter neither P1 nor P2 unchanged (equal to OptiX) (95).
- D3: rays through P2's region only: the offered leaf slots equal the CPU walk's (P1's slots tested against the ray), so they usually miss or hit P1's triangles, not P2's. (60)
- D4: a long ray crossing P1's and P2's regions is offered P1's leaf slots twice: answers repeat (duplicate candidates), sessions per ray rise by the CPU walk's duplicate count; the unit does not deduplicate. (55; dedup 15; something else 30)
**share_leaf.**
- L1: no fault. (85) A ray that reaches P2's leaf slots tests P1's triangles: hit and primitive per ray equal the CPU's (triangle test of P1's blocks against the ray). (55)
**cycles.**
- C1: a ray that does not reach N's region is unaffected (equal to the unedited tree). (90)
- C2: a ray that reaches N: one of three outcomes, my chances: (a) the unit returns after bounded work with an overflow or pending answer and our loop kernel resumes it session after session until its round counter ends (K sessions, no fault): 40; (b) the unit loops until the 30 s timeout or the driver's watchdog: a hang, GPU 1 possibly wedged: 40; (c) it ends normally (the traversal stops a node it has already entered, or the stack depth limit ends it): 20.
- C3: cycle_self and cycle_parent behave alike; cycle_root differs by at most the number of nodes in the loop. (45)
- C4: if (a), sessions per ray equal K (the round limit) and the answers repeat the same leaf slots. (50 given (a))

## Run plan (each step only after the one before passed; stop at the first fault, hang, wrong word or unexpected result)
Rules as everywhere: GPU 1 idle (nvidia-smi process list), nobody else on it, stage 0 gate for every new build hash, `timeout -k 2 30`, smallest launch first (one warp, one block, 1 launch), hit and miss rays (a ray through the edited region and a ray far from it), raw files timestamped, no TTU host binary run by hand.
0. CPU only: dump the soup:20000 GAS (stage 0 build, --no-ttu, OptiX only), run edit.py for the five edits, commit the per ray predictions (offered slots, node counts, duplicates) before step 1.
1. Build the --poke host (host only), stage 0 runs: read back equal for all five pokes. No TTU instruction.
2. share: one warp, hit ray and miss ray, then a long ray through both regions, K = 8 sessions, 1 launch (`timeout -k 2 30`); then 79 blocks. Compare every ray to the CPU walk. share_leaf the same.
3. Control: unedited tree, same rays, equal to OptiX.
4. Cycles, only after ECN has confirmed it knows (and can reset GPU 1 if it wedges, `nvidia-smi --gpu-reset` needs root): cycle_self first, then cycle_parent, cycle_root. Each: a ray that misses N's region (must equal the control), then ONE warp with ONE ray that reaches N, K = 4 sessions, `timeout -k 2 10` inside the wrapper's 30, 1 launch. If it returns: record sessions, answers, any new result word, then K 8 and one block. If it does not return in 10 s: stop everything, check nvidia-smi for the process and the GPU state, do not start another TTU launch, tell Jack and ECN.
5. Report with workload, tree, ray set, size and GPU next to every number.

## Questions for Jack before the go ahead
- OK to build the --poke host option (host code, but it is the first time we write into OptiX's tree on purpose).
- ECN: GPU 1 reset path (root needed), who to call if a launch wedges it; nothing else uses GPU 1 (check with ECN, triton is shared).
- Ask first: whether to run the cycles at all if ECN cannot reset the GPU (a hang may need a reset or reboot).

# Predictions: do optixTraverse and reorder code use the traversal unit? (2026-12-03, triton, written before any launch)
Method: ttu/bench/Trav_ser (three raygen forms, one OptiX launch and a 192 KB live code read per process, no TTU code of ours). Driver 580.196.11.
1. All three launches work, same 512 of 4096 hits; the device reports shader execution reordering support. (95 percent)
2. The optixTrace form holds the known 19 instruction traversal group, byte identical to the Setup_4 dump. (90 percent)
3. The optixTraverse + optixInvoke form holds exactly one traversal group, byte identical to optixTrace's. (80 percent)
4. The reorder form adds no TTU instruction of any class: same TTU instruction count as the optixTraverse form. (70 percent; the main way to be wrong is a reorder path that uses the unit or its cache control.)
5. The reorder form's traversal group is byte identical too. (75 percent)
6. Weak point stated in advance: the windows cover 192 KB below our own module. If a form shows no group at all, the answer for it is "not found", not "emits none". A reorder routine placed outside the windows would not be seen.

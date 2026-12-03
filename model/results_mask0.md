# Results: ray mask 0 on our own sequence (2026-12-03, triton, GPU 1). Predictions model/predictions_mask0.md. Runner ttu/bench/Mask0/run.py
Only data words and the host's instance mask change. No fault. Our flag stores carry the mask byte twice: A = top byte of word 0, B = bits 23:16 of word 2 (both stores).

## Single GAS (identity instance), clus:16 and layers:1:8, candidate loop, 1 then 32 lanes
Every pair of A, B in {00, 01, FF}, and A = B in {02, 0F, 80}.
| B | opaque geometry | non opaque geometry |
|---|---|---|
| nonzero (any A) | one session, closest hit committed | candidates, all triangles |
| 00 (any A) | CANDIDATES, all triangles in traversal order | candidates, all triangles |
No mask value rejected anything. A had no visible effect.

## Instance level group, one instance, one triangle, one session, one warp
| ray mask (A = B) | instance FF | instance 0F | instance 00 |
|---|---|---|---|
| FF | hit | hit | miss |
| 0F | hit | hit | miss |
| F0 | hit | miss | miss |
| 00 | miss | miss | miss |
Same table for opaque (committed: distance sign clear) and non opaque (candidate: sign set).
Instance 0F with A != B: (F0, 0F) hit, (0F, F0) miss, (00, FF) hit, (FF, 00) miss. So **B is the byte that is ANDed with the instance mask**; A changed nothing.

## What the unit does
- With an instance level: reject unless (B AND instance mask) is nonzero. Ray mask 0 and instance mask 0 both always miss.
- Single GAS: there is no instance mask test. B = 0 does not reject; it makes opaque geometry come back as candidates for software to decide, as if any hit were enforced. Why is not known.
- OptiX never shows this: it rejects a zero mask in software before the unit (F192). Our own sequences must do the same.

## Predictions
M1, M2, M3, M4, M5, M6 held. M7 MISSED (I expected A to be the ANDed byte; it is B, the alternative I gave 35 percent).

## Not covered
What byte A is for. Force opaque instance flags, more than one instance, cull flags together with mask 0.

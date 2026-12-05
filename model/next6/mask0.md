# Mask 0 on our own sequences, repeated on the RTX 4090 with miss rays (2026-12-05, tethys GPU 1). Predictions in predictions.md
Runner ttu/bench/Mask0/gated.py (builds and data words of F533; only data words and the host's instance mask change). Stage gate: 64 + 16 stage 0 cases passed. 80 stage 1 launches, no fault.
The mask byte is carried twice in the flag stores: A (top byte of word 0) and B (bits 23:16 of word 2).
## Single structure (identity instance), candidate loop, 1 and 32 lanes, 32 rays: clus:16 (16 triangles) and layers:1:8 (8 triangles)
| A, B | opaque, hit rays | non opaque, hit rays | miss rays |
|---|---|---|---|
| FF,FF and 00,FF | one committed hit, the closest (clus: prim 1, t 1.25; layers: prim 0, t 1.0) | all 16 / 8 triangles as candidates | nothing |
| FF,00 and 00,00 | all 16 / 8 triangles as CANDIDATES, same order as non opaque | all 16 / 8 candidates | nothing |
## Instance level, one instance, one triangle, one session, one warp
Ray mask and instance mask in {FF, 00}, opaque and non opaque, hit and miss ray: only (FF, FF) with the hit ray hits (non opaque: as a candidate). (00, FF), (FF, 00), (00, 00) give the miss result words, identical to a geometric miss.
## Against OptiX's documentation (Programming Guide 8.1)
"If rayMask & instance.mask == 0, the instance is culled." The instance level group does exactly this in the unit. For a bare structure there is no instance mask, and the unit rejects nothing; ray mask byte 0 only turns opaque hits into candidates. OptiX itself never sends it: it skips traversal in software for ray mask 0 (F192).
Predictions Z1 to Z5 held. Same as F190, F195 and F533. New: this GPU for the single structure candidate table, and miss rays.
## Not covered
Why a zero byte makes opaque geometry return candidates; more than one instance; cull flags together with mask 0.

# Predictions: committed hits on unedited OptiX triangle structures (2026-12-03, triton, after reading the structures' shapes, before any run with the unit)
Driver ttu/bench/Trav_commit/run.py, checker check.py. Scenes clus:16 (a large slanted triangle whose box is entered first but is hit late), layers:1:8, layers:1:64; 16 rays along +z and 16 along -z. Own checked build; one flag per launch; one lane first. Trees: opaque and non opaque builds have the same shape.
Baseline (C1) opaque geometry, no flags: one answer per ray, the CPU closest hit, candidate (sign) bit clear, no pending words. (90 percent)
C2 non opaque, commit nothing: one triangle per session, every triangle on the ray once, candidate bit set, order = F520 rule on the leaf boxes (order inside a leaf not predicted). (75 percent)
C3 commit nearer (tmax = t): the same rule with boxes entered after tmax skipped and no triangle at or beyond tmax returned, including ones already pending; last answer = closest. (75 percent)
C4 fixed tmax after the first answer (clus 2.6, layers 3.0): same rule with that tmax. (70 percent)
C5 opaque closest, one session: session cycles of layers:1:64 are within 1.5 times those of layers:1:8 (the unit shrinks tmax inside a session). (60 percent)
Flags, one at a time, commit none unless said:
F1 TERMINATE, opaque: one answer, no pending; on clus it is the large triangle (first in traversal order), not the closest. (60 percent)
F2 TERMINATE, non opaque: as C2 (ending is software's job for candidates). (60 percent)
F3 DISABLE_ANYHIT, non opaque: one answer = closest, sign clear. (80 percent)
F4 ENFORCE_ANYHIT, opaque: as C2. (80 percent)
F5 CULL_BACK / CULL_FRONT, non opaque: only front / only back facing triangles (OptiX's meaning: front = counter clockwise seen from the origin), same order rule. (75 percent)
F6 CULL_OPAQUE: opaque scene misses, non opaque unchanged. CULL_NON_OPAQUE: the reverse. (65 percent)
F7 mask 0: the same as no flag (as seen on a one triangle scene, F190). (75 percent)
Not run: terminate plus disable closest hit (needs the other predicated stores, which this build does not have).

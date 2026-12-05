# Traversable graph flags of the studied mappings (2026-12-04, tethys; source reading only, no run)
| program | flag | scene traced |
|---|---|---|
| RTNN | single GAS | its geometry structure |
| kNN program | single GAS | its geometry structure |
| Arkade (both samples) | single level instancing (OWL default depth 1, no motion blur) | one instance of one structure |
| TrueKNN | single level instancing (same) | one instance of one structure |
| RT-BarnesHut | single level instancing (same) | one instance of one triangle structure |
No program uses "any graph", so there was nothing to switch and nothing was measured. F628's 1,100 cycle one warp penalty applies to none of them.
Side note, not tested on these programs: in F628 (triangles) the single GAS flag with a bare structure was also about 1,100 cycles slower at one warp than one instance with the single level flag, with slightly better saturated throughput.

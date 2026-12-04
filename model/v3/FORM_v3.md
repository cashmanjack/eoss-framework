# Model v3 form (frozen 2026-12-04)

T = max(T_thr, T_chain) + T_buf, milliseconds.
- T_thr = N x (5.5 (n + l) + (6.2123 + 0.05840 K) q) / (SM x 2.5e9)
- T_chain = nl_max x 301 / 2.5e9
- T_buf = 3.7 microseconds per MB of the N x K x 4 byte output buffer
- n, l, q: per query means of nodes visited, leaf slots entered, primitives in those slots, walking RTNN's own tree (built at the cell's radius) from 20,000 sampled points (seed 15). nl_max: largest n + l among them.
- N = rows the program reads. SM is the only GPU dependent input (142 on the RTX 6000 Ada).

Tools: `walk.cpp` (g++ -O2 -fopenmp), `counts.py RTNN_DUMP_BUILD WALK DATA.csv RADIUS GPU`, `model_v3_rtnn.py`. Data must be comma separated; counts.py refuses if RTNN's points differ from the file.
Radius rule: the 99th percentile Kth neighbour distance, as in `model/blind/RULE.md`.

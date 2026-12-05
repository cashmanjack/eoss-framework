# Radius search with 2 and 8 candidates per lane (2026-12-05, triton, RTX 6000 Ada, GPU 1, written before any run of the new builds)

Inputs as F551 (ttu/bench/Adapt_1): uniform 262,144 points = queries, r 0.021; Porto 1M, first 65,536 points as queries. Every neighbor stored. File order and RTNN's query order.
Widths 1, 2, 4, 8 in one session; widths 1 and 4 are byte identical to the builds before this change. Traversal group unchanged. Launch time of our kernel only.
Known from F547 and results_quad.md: width 4 against 1 was +9 percent (slower) on uniform and about 20 percent faster on Porto. Eight candidates also declare 160 registers instead of 128.
- W1: all four widths exact against the CPU on both inputs and orders.
- W2: uniform (about 1.2 candidates per answer): width 2 within 5 percent of width 1; width 8 slower than width 1 by 15 to 60 percent.
- W3: Porto: width 2 faster than width 1 by 5 to 20 percent and slower than width 4.
- W4: Porto: width 8 faster than width 4 by 0 to 15 percent.

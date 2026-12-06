# Results: energy per query at matched query counts, our exact kNN against CLOVER hubs (2026-12-06, triton, GPU 1 RTX 6000 Ada, 300 W board, driver 580.196.11)
Predictions: predictions_matched_energy.md (committed first, with an addendum before the subset runs). Runner ttu/bench/Energy_4 (Knn_3 end to end build, cap 64, check_seq ALL PASS, stage gate 21 cases, first block of 128 queries exact on every input, hit and miss cases in the gate; CLOVER via Energy_3 clover_energy on the same point files). K 16, queries = points. Sustained windows (ours: 25 percent of the searches dropped, 6.6 to 7.0 s kept; CLOVER: 6.0 s, one discarded call), same NVML sampler (10 ms power samples, energy = integral). Whole searches, builds and list downloads included. Every list exact: ours all queries against the CPU exact lists (0 wrong), CLOVER 1,000 sampled queries (0 wrong).

## Porto 1M with 1,000,000 queries: refused by our build (no number)
The end to end host stops with "1 unfinished query in round 6" (exit 4, no fault, no hang, no list). A lane used all 1,000 traversal rounds, the most check_seq rule L3 allows. CPU count: the largest ball of a still active query is 3,341 points for the first 65,536 queries (the F595 input, which ran) and 4,574 points at round 6 of the 1M queries (11,075 later). One 8,000 round build was attempted and failed check_seq L3 (1..1000), removed, not run. Raising the cap needs a check_seq edit, not made.

## Substitute inputs: Porto first N points as points and queries
| input (points = queries) | ours: search | power | clock | util | energy per query (gross, net of idle) | CLOVER hubs: call | power | util | energy per query (gross, net) | hubs / ours (gross) |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform 262,144 | 7.44 ms | 182 W | 2,685 MHz | 72 % | 5.17 uJ, 4.36 | 25.1 ms | 166 W | 86 % | 15.86 uJ, 13.03 | 3.07 |
| Porto first 65,536 | 8.11 ms | 129 W | 2,670 | 82 % | 15.94 uJ, 12.20 | 9.86 ms | 138 W | 63 % | 20.01 uJ, 15.56 | 1.26 |
| Porto first 131,072 | 13.35 ms | 143 W | 2,670 | 84 % | 14.52 uJ, 11.55 | 13.04 ms | 154 W | 78 % | 15.26 uJ, 12.22 | 1.05 |
| Porto first 262,144 | 19.56 ms | 161 W | 2,670 | 83 % | 12.02 uJ, 9.77 | 35.62 ms | 136 W | 76 % | 18.01 uJ, 13.89 | 1.50 |
Searches in the window (ours): 938, 825, 525, 338; calls (CLOVER): 240, 632, 461, 173. Idle 27 to 32 W. Ours has 11 to 12 rounds on Porto (3 on uniform). Single run per row.

Reading: with the SAME queries, hubs spends 1.05 to 1.5 times our energy per query on Porto subsets (ours is lower, hubs is not the cheaper one here) and 3.1 times on uniform 262,144 (5.17 against 15.86 uJ, the F594 to F596 and F702 values again: 5.37 and 15.3). F702's "hubs 4 times cheaper on Porto" came from comparing 1M hubs queries with our 65,536 queries on a 1M point tree; at equal queries the picture is the reverse. Not shown: Porto at 1M points with 1M queries (ours cannot run it).
Limits: smaller Porto point sets, not the 1M tree; the 1M run is open until the L3 rounds cap is raised or the search changed; one run per row; ours 262,144 Porto runs 12 rounds, close to the host's 15 round limit.

## Scoring of the predictions
N1 (ours Porto 1M, 1M queries, 30 to 100 uJ): no number, the run is refused (missed). N2 hubs Porto 1M 19 to 25 uJ: not rerun (not needed once ours stopped; F702 value 21.7 stands). N3 (ratio ours / hubs 1.5 to 5): not testable at 1M. N4 uniform repeated: ours 5.17 (4.8 to 6.0 held), hubs 15.86 (14 to 17 held), ratio 3.07 (2.5 to 3.2 held). N5: exact held; fit under 30 s held for every run that ran. Addendum: N6 held (all three subsets finished, so the 131k and 262k coin flips both came up finished). N7 MISSED: ours 12 to 16 uJ (predicted 30 to 120) at 129 to 161 W (predicted 230 to 280); hubs 15 to 20 uJ at 136 to 154 W (15 to 30 held); ratio ours / hubs 0.67 to 0.95 (predicted 1.5 to 6).

# CLOVER scope at K 16, all N queries (2026-12-28, triton GPU 1 RTX 6000 Ada; written before any code, build or run)

Task: our exact kNN (OptiX any hit heap, ttu/bench/Knn_3 machinery, build cap 64) and CLOVER hubs, K 16, same inputs, on Porto 1M, Gowalla (1,280,969), Glove 3D (1,193,514), uniform 1M. Every point is a query for both (hubs cannot do fewer, F237), so ours also answers all N. Points are the unit cube normalized files, same bytes for both.
Device scope as results_fair_table.md: data already on the device, index or BVH build plus search, no host set up, no result copy. Ours: tree builds + extra OptiX launch + point table + search launches. Host scope: the whole call (ours total including uploads, downloads, host work; hubs host wall of dispatch_knn). Hubs is reported with and without host copies.
Failure rule: a query that is unfinished, short, or not the exact 16 nearest against a CPU kd tree (relative 1e-5 on distances, ids distinct and valid) is a failure of that method, counted in the headline cell, not a footnote. A method that does not finish an input in 300 s fails all its queries there.

- S1 hubs device scope, K 16 (ms): Porto 90 to 105, uniform 1M 90 to 110, Gowalla 100 to 125, Glove 3D 115 to 150 (F245 K 5 to K 50 cells); 0 wrong.
- S2 hubs host scope (ms): 150 to 320 on all four (F245 host column, K 16 interpolated).
- S3 ours device scope (ms): uniform 1M 30 to 80; Porto 1M 100 to 400; Gowalla 150 to 1,500; Glove 3D 100 to 600.
- S4 winners at device scope: ours on uniform 1M; hubs on Porto, Gowalla, Glove 3D. At host scope ours still wins uniform 1M.
- S5 ours exact on all N queries on uniform 1M and Glove 3D (0 failures). Porto and Gowalla: at least one input has failures or does not finish within 300 s (heavy duplicates and clusters; the cap on the per query heap offer count).
- S6 hubs 0 wrong on all four (F245).
Decision rule: ours is called the winner of a cell only if it has 0 failures and a lower device scope median of 10 warm calls than hubs' median of its own span.

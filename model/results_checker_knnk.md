# Results: check_seq knn rules take the heap size from the build metadata (2026-12-06, triton, CPU only, no GPU)
Approved by Jack (2026-12-06): "edit check_seq.py so the knn rules take the heap size from build metadata, default 16. Rerun every earlier knn build through it and show they all still pass."
No predictions file was committed before this task (a deterministic checker edit); stated here so it is not mistaken for one. The expectation I had: every earlier build passes unchanged, a wrong K in the metadata fails.
## The edit (diff in notes/check_seq_knnk_20261206.diff, 12 lines)
- `kk = meta.get('knn_k', 16)`; the heap range is R128 to R(130+2K) (K 16: R128 to R162, as before); layout distances R128.., ids R(128+K).., three masks R(128+2K).. .
- K2: the number of initializations is 2K (K 16: 32, as before). K3 uses the same range. K1, K4, K5 untouched.
- New rule K0: K is 1..61 and the recorded top register (meta top_reg) equals the last mask register R(130+2K), so a metadata K that disagrees with the register map the builder recorded fails. Every earlier build records top_reg 162.
- build_rtnn.py is NOT changed in this edit: it does not write knn_k yet (the default 16 applies to it).
## Check: every earlier knn build through the new checker
48 builds made with the current build_rtnn.py by the flag sets of Knn_2 and Knn_3: kinds full, dist, none (--inline none), full4 (--knn4); caps 64, 512, 4096, 8192; stage 0 (rounds 1), stage 0 (rounds 5), stage 1 (rounds 1000). Before the edit: 48 of 48 ALL PASS. After the edit: 48 of 48 ALL PASS, output lines identical (same sha256 per build, diff empty). Negative test: the same stage 1 build with knn_k 17 in its metadata FAILS (K0), with knn_k 16 PASSES.
Not covered: builds of earlier sessions that no longer exist on disk and were made by older versions of build_rtnn.py (the matrix rebuilds from the current one). Nothing for K 50 yet: that needs build_rtnn.py to write knn_k and a K 50 builder (task 4).

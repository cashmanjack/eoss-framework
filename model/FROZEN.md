# Model v1, frozen for the blind test (written 2026-11-24, revised 2026-11-24 to make the calibrated version primary; tethys; before any new data exists)

This file records exactly which model is under test. Nothing listed here may change before the blind test is scored. If a file below changes, the
prediction script refuses to run (it checks the hashes in the block at the end of this file), and the test is void until a new freeze is committed and
announced as a different model version.

## Versions under test (revision: the first version of this file made the uncalibrated form the only test, which tests what F245 already showed fails)

- **PRIMARY: model v1-S, the calibrated model of F422 and F424.** The v1 form below with the callback cost measured through one fixed procedure on a
  small sample of the new dataset (procedures and sample sizes in `model/blind/RULE.md`, fixed there before any new data). Mappings: RTNN, TrueKNN, Arkade.
  This is the version the paper's claim is about (F422: 15 of 15 rows and 7 of 7 headline rows inside a factor 2 on the 5090 with the callback calibrated on
  the same input; F424: 1.27 and 1.09 of the 4090 kernel; both calibrated on the same input, so not blind). The first blind use of it is this test.
- **SECONDARY: model v1 uncalibrated** (cb - cbref = 0), RTNN only, kept as a row so the known failure stays on record (see "Known behaviour").
- **RELATIVE rows** (configuration and reordering speedups with frozen predictors): Arkade pinned over device output buffer, kNN register heap over original heap, RTNN unsorted over sorted queries (R3, from a BVH dump).

## What is frozen

- Name: model v1, the combined form of Finding 236 (frozen 2026-11-17, form commit `eb22f98`, text in `model/priorworks/FORM_combined_v1.md`).
- Repository state when this file was written: `d46e93f` (main, 2026-11-24). The tracked model files below have not
  changed since their commits: `model_v1_rtnn.py` last changed in `5ced603` (2026-11-18), `FORM_combined_v1.md` in `eb22f98` (2026-11-17).
- Form: T(launch) = max(T_throughput, T_chain), per launch.
- The part used in the blind test is the RTNN search launch, as in `model/priorworks/model_v1_rtnn.py` (`predict`, unchanged):
  - T_throughput = (110 + (4.9 + cb - cbref) q_mean) N / (SM x CLK), q = 1.10 Ce + 1, Ce = K (C + 1) / (S + 1) if S > K else C.
  - T_chain = (largest q) x 575 / CLK.
  - C = points in the query's Chebyshev ball of radius r (self included), S = points in its Euclidean ball (self included), both exact on the CPU with a
    kd tree (`replay_counts`). The radius is the F245 rule: the smallest radius at which 99 percent of 3,000 sampled queries have K other points inside
    (`radius99` in `blind_pipeline.py`, seed 5). K is a parameter (v1 was written with K = 50; generalizing K is the only change ever made, F245).
  - cb - cbref = 0 in a blind prediction (see `model/blind/RULE.md`): the callback cost is the uniform reference's, so cbref cancels and the prediction
    uses only the constants below.
  - Output: milliseconds for the search launch only (RTNN's "time search compute"); no query sort, no geometry build, no result copy.
- RTNN primary: the same form with cb - cbref = d_S, where d_S = max(cbS - cbref, -4.9) and cbS = max(0, (T_real - T_stub) x SM x CLK x 1e-3 / (nq x 1.10 x mean cube count of the
  sampled queries)): T_real and T_stub are RTNN's "time search compute" (ms, median of 3) on the sample with the real build and the stub build (intersection program
  without distance check and without result write, the F216 definition, `notes/rebuild/patches/rtnn_stub_radius_tethys.diff`). This is variant S of Phase 13
  (`blind_pipeline.calibrate`, frozen hash below) and the definition of F422 and F424; the changes are that it is run on a sample, as Phase 13 did, and revision 1 below.

- **Revision 1 of variant S (2026-11-25, before any new data): the cost is divided by the called candidates, not by the cube count.** cbS = max(0, (T_real - T_stub) x SM x CLK x 1e-3 / (nq x 1.10 x mean Ce)), with Ce = K (C + 1) / (S + 1) if S > K else C for each sampled query (the F116 rule the prediction itself uses in q = 1.10 Ce + 1). Reason: the original divided by 1.10 x the mean cube count C; when the sphere holds more than K points the ray ends after K sphere hits and only Ce candidates are called, so cb (a cost per called candidate, added to 4.9 per candidate in the form) was under estimated by C / Ce (about 2 at the dry run radius: C 192, Ce 93). On the inputs of F422 and F424 (r 0.05, C 93.8, S 50.5, K 50) Ce is 92.0, within 2 percent of C, so those findings are unchanged. The original definition stays recorded (`blind_pipeline.py`, Phase 13).
- TrueKNN primary (F216 (b), `score_model_v1.py`): per round B = f0_cycles x 1.485 / (SM x 12.8) / CLK x 1e3 ms (f0_cycles = callback cycles of the round from the recorder
  of the port), chain = (largest box count of an active query in the round) x 5,800 / CLK x 1e3 ms, launch time = sum over rounds of max(B, chain). Rounds, active sets and
  box counts come from the CPU replay (F158 stop rule: a query stops when its box count - 1 >= k, radius doubles from r0). For a new dataset f0_cycles of a round is
  not measured on the full run: it is cycles per replay box hit, measured on the sample run, times the replay box hits of the round (the one extension of the F216 form;
  it is stated in RULE.md before any data).
- Arkade primary (F216 (b), F151, `score_model_v1.py`): T = max(A, B), A = T_ref x F_d / F_ref (T_ref and F_ref: event time and callback cycles f0 of the reference launch,
  100,000 points and 100,000 queries uniform 2D, radius 0.005, device output, float distance, measured on the same GPU in the same session; F_d: callback cycles of the
  new dataset, measured on the sample queries and scaled by the query count), B = (largest per lane count of a warp, 1.10 x exact cube count) x 21,000 / CLK x 1e3 x 0.09
  (float distance). Output buffer: device (the fixed build with DEVOUT).
- Relative row R3 (reordering): RTNN launch time unsorted over sorted queries and points (unsorted = `-qs 0 -ps 0`, sorted = RTNN defaults, both `-p 0 -s 0`, radius mode). Inputs: a BVH dump of each configuration (RTNN_DUMP: the GAS the process built, the points, the radius, the queries in launch order; taken
  before any prediction, no timing) and the CPU replay of that BVH (`model/replay`: `make_table.py`, `replay_aabb`, `reuse_aabb` built from the repository sources; NSM = the GPU's SM count, one window when fewer than two waves of warps). Form (F123 reuse feature with the F127 refit, nodes variant, "fixed + m"):
  cycles per query = c0 + cq q + m miss, q = mean primitives in entered leaf slots + 1, miss = PAR1 S1 (1 - share(h, PAR2, PAR3)) (raw / dedupe)^(-PAR4), S1 = KK x (node fetches of the measured warps) / (their rays), share = sum over the reuse histogram h of hist / (1 + (d / PAR2)^PAR3) over the total;
  the speedup is the unsorted over the sorted cycles. Constants: PAR = [0.92177597, 1.21423848, 474.780844, 2.09651930, 1.0] (`notes/q11/reuse_feature.json`, share_k1, fitted on triangle launches only), KK = 7.4551019, [c0, cq, m] = [114.09, 5.52, 1.43]
  (F127, fitted on the three radii of the 100,000 point configurations on the 4070 Ti; its held out |log ratio error| was 0.06 on the 1,000,000 point configurations). Checked on the stored 4070 Ti histograms: predicted 1.39 and 1.49 against measured 1.37 and 1.60.
- Not predicted by v1: hubs (CLOVER) and the winner call. The hardware BVH replay with real GAS bytes (`model/replay`) needs a GPU dump of the structure and is not part
  of the frozen form: "replay" means the kd tree replay counts that v1 uses.

## Constants (every one with its source; none is refitted)

| constant | value | source |
|---|---|---|
| fixed cycles per query per SM | 110 | F127 refit on the 4070 Ti, 12 configurations (`notes/q12/rtnn_refit.txt`) |
| cycles per hardware candidate (cq) | 4.9 | same |
| hardware candidates over exact cube count | 1.10 | F125 (recorder builds, 4070 Ti) |
| ray ends after K sphere hits: Ce = K (C+1)/(S+1) when S > K | rule | F116 |
| chain latency per candidate, L | 575 cycles | F133 (unloaded call, sorted RTNN, one warp per SM) |
| clock constant CLK | 2.5e9 Hz, for every GPU | F236; F255 kept it for the 4090 |
| SM count | 142 (RTX 6000 Ada), 128 (RTX 4090), 60 (RTX 4070 Ti) | chip specification, the only quantity that changes with the GPU |
| TrueKNN callback to wall factors | 1.485 and 12.8 | F160 (`score_model_v1.py`) |
| TrueKNN chain latency per candidate | 5,800 cycles | F133 (kNN round 4, one warp per SM, k 16) |
| Arkade chain latency per call | 21,000 cycles | F133, F207 (double pow, unloaded) |
| Arkade float over double | 0.09 | F151 (0.18 ms against 1.97 ms, device output) |
| Arkade pinned output cost | 0.33 ms per MB of result buffer | F145, F151 (triton) |
| kNN register heap speedup | 4.02 | F138 (rounds 1 to 4 total; 4.45 and 4.34 to 4.48 on the 4090, F255, F424, F425) |
| R3 reuse share parameters PAR, KK, refit [c0, cq, m] | see R3 above | F123 (`notes/q11/reuse_feature.json`), F127 (`notes/q12/rtnn_refit.txt`) |
| callback cost of the uniform reference, cbref | 1.0110154 cycles per candidate | `uni3_ref.csv` (uniform 3D, radius 0.0232, K 50) full minus stub runs, `notes/q34/raw/rtnn_uni3_ref_ref_*_20261117T161003_*`; cancels in a blind prediction |

Calibration data files behind these constants live in `notes/` (not in git); their hashes are in the private list below so a later change is visible.
The input `uni3_ref.csv` itself was on triton's /dev/shm and is not available on this machine; its hash was not recorded in the repository.

## Expectation, written before any new data (2026-11-25)

The calibrated absolute prediction (primary RTNN, TrueKNN, Arkade) is expected to hold on uniform data (where the callback calibration was shown to work, F422, F424) and to MISS on clustered and surface data
(Porto 1M, Gowalla, Glove 3D, Manuscript, 3DRoad), by factors that grow with the clustering, as the sample calibration did in Phase 13 (1 of 24 F245 cells inside a factor 2, ratios 1.9 to 3,360; uncalibrated
1 of 24, 1.8 to 3,130). The relative rows are expected to be closer than the absolute rows where the missing term cancels in the ratio. None of these expectations is a pass mark (`model/blind/PASS.md` is Jack's).

**Arkade absolute row, fixed launch cost (2026-11-25, before any new data; F602).** The Arkade primary form has no fixed launch term: A scales the whole reference time by the callback ratio, so the fixed part of a launch shrinks with it. On the dry run dataset the fixed part is about 0.7 ms (0.68 ms at 32 queries, 0.84 ms at 10,000), and the prediction came out 2.63 times low. The Arkade absolute row is therefore expected to UNDER predict on launches where fixed cost dominates (the 10,000 query launches of this protocol, where the callback part is a fraction of a millisecond). This is an expectation, not a model change and not a pass mark: no constant or form is altered, and the row is scored as frozen.

## Known behaviour before the test (uncalibrated secondary version; the calibrated primary is known only on the same input)

Calibrated on the same input, not blind: F422 15 of 15 rows inside a factor 2 (5090), F424 within 1.09 to 1.27 of the 4090 kernel (both on uniform inputs, callback from the
real minus stub difference of the full launch); F216 (b) with measured callback costs on the same inputs scored 6 of 14 inside a factor 2 over RTNN, TrueKNN and Arkade (model v1,
F236, median factor 2.1; Arkade 1 of 6, all under predicted 1.7 to 3.4).

**The sample calibration of this test has already been scored once, and it failed.** Phase 13 (variant S, RTNN callback from real and stub runs on a random 2 percent of the queries,
F245's 24 cells, `model/priorworks/results_blind_cal.md`): measured / predicted 1.94 to 3,360, 1 of 24 cells inside a factor 2, rms of ln ratio 4.4, median |ln ratio| 3.1; the
uncalibrated form had 1.84 to 3,130 and 1 of 24, so on those datasets the sample callback calibration changes almost nothing: the misses are not (mainly) the callback cost
(non uniform inputs: Porto 1M, Gowalla, Glove 3D, Manuscript, 3DRoad). Variant D of the same table (callback fitted to make the subset launch time exact) over predicts by 3 to 30 times
(0 of 24). So the expected outcome of the primary RTNN row on non uniform data is a miss of the same kind, recorded before the test; uniform data is where the calibration was shown
to work (F422, F424).

Uncalibrated secondary version (recorded so the result cannot be spun afterwards):

- On the 24 F245 cells (8 datasets x K 5, 50, 128) this uncalibrated form under predicts every cell: measured / predicted ranges from 1.8 to 3,130,
  median 61, rms of the natural log ratio 4.7, and 1 of 24 cells is inside a factor 2 (`model/priorworks/results_blind_cal.md`, column "ratio uncal").
  The uniform inputs are closest (1.8 to 10), surface and clustered inputs are the far misses (Gowalla, Glove 3D, Porto 1M: 100 to 3,000 times).
- On the 4090 with synthetic uniform inputs the form transfers within a small factor only (F255); the constants were measured on other chips.
- So the expected outcome of the blind test is: predicted is a lower bound, measured above it, by a data dependent factor. A prediction inside a factor 2
  on a non uniform dataset would be a surprise, not the baseline.

## Hashes (checked by `model/blind_tools/blind_predict.py` before every prediction)

Tracked files, first 12 hex digits of the sha256 (the push scan refuses longer hex runs), taken at the repository state above. Lines in this exact form are read by the script.

```
37b91d86e0a4  model/priorworks/model_v1_rtnn.py
c18941b6fb3f  model/priorworks/FORM_combined_v1.md
37f5204d0555  model/priorworks/score_model_v1.py
cd12dd7900e2  model/priorworks/predict_critical_path.py
13a0a3ae162d  model/priorworks/predict_priorworks.py
976e7d8cee3b  model/priorworks/blind_pipeline.py
ae4a9fb9c53f  model/priorworks/results_model_v1.md
026d053c487b  model/priorworks/results_blind_cal.md
```

Calibration data files (private, in `notes/`, not tracked; recorded here for later comparison):

```
c00577e6736c  notes/q12/rtnn_refit.txt
6a2142b63739  notes/q34/raw/rtnn_uni3_ref_ref_full_20261117T161003_1.txt
b56b4450a9c0  notes/q34/raw/rtnn_uni3_ref_ref_full_20261117T161003_2.txt
7d4d062c8731  notes/q34/raw/rtnn_uni3_ref_ref_stub_20261117T161003_1.txt
51dfe0203b76  notes/q34/raw/rtnn_uni3_ref_ref_stub_20261117T161003_2.txt
```

(The private block uses the same line form in a second code block; the script reads only the first block and checks tracked paths.)

## Tools added after the freeze (not part of the model)

`model/blind_tools/` (prediction, measurement and scoring scripts) and `model/blind/RULE.md` are written after this file. They contain no model
constants of their own: the prediction script imports `model_v1_rtnn.py` and only passes SM through.

---

# Model v2, second pre-registered version (frozen 2026-12-03, tethys; alongside v1, which is unchanged)

Frozen BEFORE the corrected comma separated runs of Gowalla, Glove 3D and Manuscript exist (F604). RTNN has never been timed on the 3D versions of these three. Any change to the form or a constant is v3.

## What is frozen
- Scope: the RTNN knn mode search launch only. Not radius mode, TrueKNN, Arkade, hubs, query sort, geometry build or result copy.
- Form: `model/diag/FORM_v2.md`, code `model/diag/model_v2_rtnn.py`. Constants 110, 4.9, 1.10, 575, 2.5e9, and 3.7 microseconds per MB (F220). SM count is the only GPU dependent input. All constants were measured before this task; none is fitted on the 24 cells.
- Input rule: C and N come from the points the program really built. Before a prediction is scored, the data must be in a form the program reads (RTNN: comma separated).
- Predictions for all 24 cells (v1 and v2, every set read as 3D): `model/diag/v2_predictions_24.json`. Scorer: `model/diag/v2_rescore.py`.
- Glove 3D caveat: its rebuilt file is not byte identical to triton's (replay mean C differs by 0.8 percent at K 5).

## How v2 was made (so it is not mistaken for a blind model)
Its shape was chosen after seeing the 24 cells of the old table, and the buffer term was added after seeing the errors. For the five comma separated sets (15 cells) every score is a fit to known data, not a test. The nine corrected cells are the first data it has not seen.

## Expected behavior on the nine corrected cells (written before any such run; these can fail)
- E1: v2 predicts below the measured time on at least 7 of 9.
- E2: v2 predicted over measured lies in 0.15 to 1.2 on all 9.
- E3: v2 is within a factor 2 on 3 to 7 of 9, and its mean absolute ln error is 0.4 to 1.2.
- E4: in each of the three sets, predicted over measured is lower at K 128 than at K 5.
- E5: v1 predicted over measured is below 0.5 on all 9.
- E6: the chain term sets none of the nine predictions.

## Known limits
- **K 128 under prediction.** On the known cells predicted over measured is 0.21 (dragon), 0.22 (bunny, uniform), 0.31 (3DRoad), 0.43 (Porto) at K 128, and falls from K 5 to K 128. A cost per candidate that grows with K is the untested guess. v2 has no term for it.
- **Under prediction in general.** All 15 known cells are predicted below measured (0.21 to 0.68). Only 7 of those 15 are within a factor 2.
- **Mochi.** v2 is not a Mochi model. Its throughput form on Mochi's recorded counts gives 0.034 to 0.050 ms against 0.099 to 0.239 ms measured (2.0 to 4.8 times under), and warp maxima do not close it (F607). Expect any Mochi like launch (about one candidate per query, refitted tree, few queries) to be under predicted by a factor of 2 or more.
- **Fixed launch costs** are only the 110 cycles and the buffer term; launches near 1 ms are uncertain.
- No occupancy, warp balance, node or memory term. The 1.10 box factor was 1.01 to 1.11 on the recorder runs.
- Calibrated on the RTX 6000 Ada times only. No claim for other GPUs.

## Hashes (v2; first 12 hex digits of sha256). The v1 checker reads only the first code block of this file.

```
eaac8e951be2  model/diag/model_v2_rtnn.py
e5be60d6468b  model/diag/FORM_v2.md
8540f5f1818b  model/diag/v2_predict.py
11d310af848e  model/diag/v2_rescore.py
abc3cec59f8d  model/diag/v2_predictions_24.json
5444c8fb4da9  model/diag/fair_prep.json
```

## v2: correction and additions (2026-12-03, appended after the freeze commit 27d6faf; the form, code and hashes above are unchanged)

**Correction.** The text above says v2 was frozen before the corrected comma separated runs existed and calls the nine corrected cells unseen data for this freeze. That is wrong. Triton had run them (predictions c3ebc8c 10:07, run 10:09, results c3df16d 10:11) before the freeze commit (10:20). What does hold, by commit order:
- v2's form (`model/diag/FORM_v2.md`) was committed at ceadee5, before those runs, and is unchanged.
- v2's nine values were committed in c3ebc8c (`model/priorworks/predictions_rtnn_comma.md`) before the run, and equal the frozen file's. Those nine v2 numbers are blind.
- E1 to E6 were written without the results having been read, but after they existed. They are NOT pre-registered and must not be cited as such. For the record: E1, E2, E3, E4, E6 held; E5 missed (v1 predicted over measured is 0.56 on Manuscript K 5).

**Rescore, all 24 cells** (`model/diag/results_v2_rescore_24.md`): v1 mean abs error 380 ms, mean abs ln 3.31, 1 within 2x, r 0.14 (linear), 0.57 (ln). v2: 211 ms, 0.74, 13 within 2x, r 0.985, 0.986.

**Expected behavior on data after these 24 cells** (written knowing all 24; this is the pre-registration that counts from here on). For a new dataset the program reads correctly, RTNN knn search launch, RTX 6000 Ada, K 5, 50, 128:
- N1: v2 is below the measured time on at least 80 percent of cells.
- N2: predicted over measured lies in 0.2 to 1.2 on at least 90 percent of cells.
- N3: about half the cells are within a factor 2 (between 35 and 75 percent); mean abs ln error 0.4 to 1.0.
- N4: predicted over measured is lower at K 128 than at K 5 on most datasets.
- N5: v2's mean abs ln error is below v1's.
These are expectations, not pass marks.

**Known limits, with all 24 cells.** v2 is below the measured time on all 24 (0.21 to 0.95). K 128: 0.21 to 0.51. The K trend holds on the corrected sets from K 5 to K 128 (Gowalla K 50 is the highest of its three, so it is not monotonic). The Mochi limit above stands unchanged. No recorder run has checked the 3D candidate counts of the three corrected sets. Before any blind test: `blind_pipeline.py` and `model/blind_tools` hand the data file to RTNN unchanged, so a space separated file would repeat F604; v2's input rule requires comma separated data and a check that the program loaded the source points.

## Pre-registered expectations for the blind test (2026-12-03, before any new dataset is chosen or run; no model change)

1. **Arkade absolute row (v1 primary): it has no fixed launch term (F602).** It is expected to UNDER predict (measured above predicted) on launches where the fixed part dominates, which includes the 10,000 query launches of this protocol. Already written on 2026-11-25 above; restated here so both expectations stand together. A miss of this kind is expected and is not repaired after the fact.
2. **v2 under predicts every cell, worst at K 128.** On all 24 known cells v2 predicted less than measured (0.21 to 0.95; at K 128 0.21 to 0.51). Expected on a new dataset: v2 below measured at every K, and predicted over measured lowest at K 128. This is stronger than N1 and N4 above, which allow some exceptions; both are scored as written.

Where v2 can be scored: it is a kNN mode model. The primary RTNN rows of `model/blind/RULE.md` are radius mode, where a ray does end early, and v2 does not apply to them. v2 is scored only against kNN mode search times (`blind_measure.py`), and only if its predictions (`model/diag/model_v2_rtnn.py`, C from the source file's points) are committed and pushed before that measurement. No tool does that step yet.

Tool revision, same day: `model/blind/RULE.md` revision 2.4 (comma conversion and load check, F604). The tools are not part of either model.

## Restore of a frozen file (2026-12-04, triton; approved by Jack; no model change)

`model/priorworks/results_blind_cal.md` is in the v1 hash block above. Commit 83522fe (2026-12-03, the F517 rerun on comma separated files) regenerated it, so the v1 prediction and measure tools refused to run (F611). The file is restored byte for byte from 83522fe~1 (hash 026d053c487b, as recorded above). The regenerated F517 version is kept unchanged as `model/priorworks/results_blind_cal_f517.md`. No other frozen file and no hash line was changed. Note for later reruns: `model/priorworks/score_blind_cal.py` prints to standard output and its usage line redirects into the frozen name; redirect to a new name instead.

The text in this file that cites "model/priorworks/results_blind_cal.md" refers to the restored (pre F517, space separated input) table; F516 and F517 say which of its cells are invalid.

# Model v3, third pre-registered version (frozen 2026-12-04, tethys; v1 and v2 unchanged)

Frozen after all 24 cells were known and before any dataset outside them has been timed with RTNN's knn mode (checked against origin/main on 2026-12-04, up to Finding 550). It is a fit to those 24 cells, not a blind model.

- Scope: RTNN knn mode search launch only, as v2.
- Form `model/v3/FORM_v3.md`, code `model/v3/model_v3_rtnn.py`. Fitted on the 24 cells: 6.2123 and 0.05840. Chosen on them: 5.5 over 0.56 (rule committed before the counts), the K term, the form. Taken from earlier measurements: 5.5 (random ray cost per node), 301, 3.7, 2.5e9.
- Unlike v2 it needs a tree build before predicting (RTNN's dump build, OptiX only, nothing timed).
- Results on the 24 cells (`model/v3/results.md`): in sample 0.188 mean abs ln error, 24 of 24 within a factor 2; leave one dataset out 0.221, 24 of 24, 122 ms mean abs error (v2: 0.74, 13, 211 ms).

Expected behavior on new datasets (RTX 6000 Ada, K 5, 50, 128; can fail):
- P1: within a factor 2 on at least 70 percent of cells.
- P2: mean abs ln error 0.2 to 0.5, and below v2's on the same cells.
- P3: predicted over measured in 0.4 to 2.5 on at least 90 percent of cells.
- P4: the chain term sets no prediction.

Known limits:
- Worst known cells: Gowalla K 50 and 128 over predicted (1.82 and 1.42 in sample, 1.93 and 1.55 held out); bunny, dragon and uniform K 128 under predicted (0.59 to 0.65).
- 5.5 is a cost measured on random rays at saturation; using it per node plus per leaf slot entered is a choice that scored better, not a measured mechanism. The cost per candidate growing with K is fitted and unexplained.
- Counts come from trees built on an RTX 4090, times from the RTX 6000 Ada. No claim for other GPUs, other drivers, Mochi like launches, radius mode, or fixed launch costs near 1 ms.

Hashes (v3; first 12 hex digits of sha256):

```
c59736165739  model/v3/model_v3_rtnn.py
5fe16cb4d699  model/v3/FORM_v3.md
bb64c214d28a  model/v3/walk.cpp
7a581a6614e3  model/v3/counts.py
c815bfcf3d3e  model/v3/counts_24.json
0bbde88f3cf7  model/v3/v3_predictions_24.json
3cb75654c82a  model/v3/fit.py
```

---

# Revision (2026-12-04, triton, before any blind dataset exists): v3 is the primary RTNN model

Asked for by Jack. No model file, constant or hash changes; only which row is primary.

- **PRIMARY for the RTNN search launch: model v3** (above), kNN mode, predicted with `model/blind_tools/blind_predict_v3.py` and scored against the kNN mode search time. Its expectations P1 to P4 and known limits above stand.
- **Secondary:** model v2 (kNN mode), model v1 uncalibrated (radius mode), and the old calibration row v1-S (radius mode), which is kept and not redesigned.
- **Written expectation for the calibration row (F555):** with clean builds the stub is not faster than the real program, the callback cost clamps to zero, d_S = -1.0110154, and the row equals the uncalibrated v1 form with its per candidate cost lowered by the constant 1.011 cycles (4.9 to 3.89). It carries no information beyond uncalibrated v1. (A constant per candidate, not a constant number of milliseconds.) If a future stub did come out faster than real, this expectation fails and the row is reported as it comes.
- **TrueKNN and Arkade rows are unchanged**: v3 does not predict them, so their primary status stays with v1-S as written above.
- **Earlier validations of v1-S** (F422 on the RTX 5090, F424 on the RTX 4090) were calibrated on and compared with probe builds. They describe that program, not RTNN (F555). F424 is to be rerun on the 4090 by tethys.

## Revision (2026-12-05): variant S compares a no termination build with the stub

See `model/blind/RULE.md` revision 2.12. The stub of the F216 definition never ends a ray early, so against the real build it did not traverse the same way. Revision 1 of variant S (called candidates) and the F555 expectation no longer apply. Model files and hashes are unchanged.

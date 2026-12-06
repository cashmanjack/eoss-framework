# Blind test rule, version 2 (2026-11-24, tethys; written before any new dataset exists)

Replaces version 1 (commit b5196fa), which made the uncalibrated model v1 the test. That tested a form we already knew fails (Finding 245, Phase 13). The primary
test is now the calibrated model of F422 and F424 (`model/FROZEN.md`, "Versions under test"). Version 1 stays in git history; the tools and guards built for it are kept.
Changing this file after a calibration or prediction file of a new dataset exists voids that dataset.

## The rule

**Callback cost may be measured only through the fixed procedures CP-RTNN, CP-TK and CP-ARK below, each run once per dataset on the sample defined here. Every other
number in a prediction comes from the CPU or from constants in `model/FROZEN.md`. All predictions (primary, secondary, relative) are committed and pushed before any
full run of any program on the dataset.**

Allowed before the predictions are committed:
1. Anything computed on the CPU from the dataset file (counts, radii, replay).
2. The sample runs of the three procedures, exactly as written, and the Arkade reference launch (a known input, not new data).
3. The GPU's SM count from its specification (table in `model/FROZEN.md`).
4. Building the BVH of RTNN on the dataset and dumping it (RTNN_DUMP: the GAS, the points, the radius and the queries in launch order) in the sorted and in the unsorted configuration, **with no timing** (revision 2.3): the process is
   killed through its own handle as soon as the query file is complete, its output is discarded and never parsed or stored, and the dump files stay private (never in git). The dump is the input of the CPU replay of row R3.

Not allowed, in any form, before the predictions are committed:
- a full run (all queries or all points) of RTNN, TrueKNN, Arkade, kNN or any other program on the dataset, in any configuration, including the relative rows;
- any other sample (size, seed, fraction, subset, other radius or K), a second sample run chosen after seeing the first, or a change of a procedure after its first use;
- any ncu, counter, probe reading or timing taken on the dataset other than the output of the procedures (the dump of item 4 keeps no timing);
- a constant adjusted after seeing a measurement.
A procedure run that fails (crash, timeout) is reported and repeated identically (same seed and command); if it fails again that mapping is a missing row for that dataset.
After the full measurement a fitted or recalibrated variant may be computed, labelled POST HOC, and is never scored as a blind prediction.

## Rows

Per dataset and per K (the dataset list and the K list are fixed in `PASS.md` before the first calibration):

| row | version | predicted by | measured quantity (full run) |
|---|---|---|---|
| RTNN search launch | PRIMARY v1-S | CP-RTNN + replay | RTNN "time search compute", median of 3, radius mode `-r R -k K -p 0 -s 0 -m 0 -d 0` (no `-sm`; revision 2.2) |
| TrueKNN launch spans | PRIMARY v1-S | CP-TK + replay | sum over rounds of the recorder's per round GT span (ms), median of 3 |
| Arkade kernel, device output, float | PRIMARY v1-S | CP-ARK + reference launch + replay | `KERNEL queries` event ms, DEVOUT=1, recorder off, median of 3 |
| RTNN search launch | SECONDARY v1 uncalibrated | replay only (`blind_predict.py`) | same as the RTNN primary row |
| Arkade pinned over device kernel time | RELATIVE R1 | primary Arkade prediction + 0.33 ms per MB | pinned kernel ms / device kernel ms, same build, medians of 3 |
| RTNN unsorted over sorted queries and points | RELATIVE R3 | BVH dump + CPU replay + frozen reuse model (FROZEN.md) | RTNN `KERNEL queries` event ms, `-qs 0 -ps 0` over defaults, radius mode, medians of 3 |
| kNN register heap over original, launch time | RELATIVE R2 | 4.02 (F138) | sum of the GPU time of all `optixLaunch` kernels (ncu `gpu__time_duration`, clocks not locked), original / register heap, medians of 3 |

Excluded and why (so no row can be added after the fact): the ray ordering speedups of F113 to F123 are for triangle scenes with camera and bounce rays, not for point datasets; TrueKNN, Arkade and kNN have no frozen reordering predictor.
The kNN register heap predictor is the F138 constant, which does not depend on the dataset; it is scored because F255 scored it. The RTNN reordering row R3 (excluded in versions 2.0 to 2.2) is restored by revision 2.3.

## The procedures (all use the 4090 or whichever GPU the test names; one GPU, idle by nvidia-smi PIDs and utilization, never by process name; a 2 s warmup process before every run; `timeout -k 2`; SM clock recorded per run)

Common: the dataset is a text file with one point per line (3 columns, comma or space; Arkade uses columns 1 and 2, z = 0). Points are float32 widened to float64 for the CPU.
K and the datasets are those announced in `PASS.md`. Radius rule R(K) (F245): the smallest radius at which 99 percent of 3,000 queries drawn with `default_rng(5)` have K other points
inside (kd tree, L2, the K+1 th distance quantile 0.99). r0 (TrueKNN, Arkade) = the smallest nonzero distance among the 4 nearest neighbours of 100 points drawn with `default_rng(5)`.

**CP-RTNN** (variant S of Phase 13, F422/F424 definition). nq = min(N, max(round(0.02 N), 50,000)) (revision 2.2, see below); sample = the queries `idx = sort(default_rng(11).choice(N, nq, replace=False))`, written to a file,
points = the whole file. Run the real build and the stub build of RTNN (build for this K) 3 times each in radius mode: `-f DATA -q SAMPLE -r R(K) -k K -p 0 -s 0 -m 0 -d 0`, `RTNN_DRAM_GB=11.5958`.
T_real, T_stub = medians of "time search compute". cbS = max(0, (T_real - T_stub) x 1e-3 x SM x 2.5e9 / (nq x 1.10 x mean cube count of the sampled queries)), d_S = max(cbS - 1.0110154, -4.9).
Prediction = `model_v1_rtnn.predict(N, K, C, S, d_S)` with C, S the replay counts of all N queries. Stub build: the F216 stub (no distance check, no result write, traversal and calls unchanged).

**CP-TK** (F216 (b) with one stated extension). m = max(5,000, round(0.02 N)); sample = the points `sort(default_rng(21).choice(N, m, replace=False))` written to a file (points and queries both,
as the program does). Run the port (`sample03-trueknn SAMPLE m 3 r0 K OUT`, device buffer build) 3 times; per run take the sum over all rounds of f0_cycles. cpc = median over runs of
(sum of f0_cycles) / (sum over the same rounds of replay box hits on the sample, computed on the CPU with the same radii and stop rule). For the full dataset the CPU replay gives per round the
active set, the box hits h_r and the largest active box count c_r (F158 stop rule, radius doubling from r0, at most 60 rounds). Prediction = sum over rounds of max( cpc x h_r x 1.485 / (SM x 12.8) / 2.5e9 x 1e3 ,
c_r x 5,800 / 2.5e9 x 1e3 ) ms.

**CP-ARK** (F216 (b), F151). Queries Q = `default_rng(7).choice(N, 10000, replace=False)` (the 10,000 query points of the paper's protocol), appended after the N points; radius R_A = the smallest r0 x 2^i such
that 99 percent of the 10,000 queries have 50 points within r (L2 on columns 1 and 2). Probe build of the float device build (`-DNOCAND -DFLOATVAR=2`, KN 50, NORM 2, probes on), DEVOUT=1.
Reference launch (once per GPU session, before the first dataset): the same build on `ark2e5.txt` (100,000 points + 100,000 queries, radius 0.005, regenerated by `ttu/bench/Base_1/gen_inputs.py`), 3 runs, T_ref = median event ms
(`KERNEL queries`), F_ref = median f0_cycles. Sample run: the points and the first 1,000 queries of Q, radius R_A, 3 runs, F_s = median f0_cycles, F_d = F_s x 10.
A = T_ref x F_d / F_ref. B = (largest value over warps of the largest per lane count, count = 1.10 x exact cube count of radius R_A, lanes in Q order, 32 per warp) x 21,000 / 2.5e9 x 1e3 x 0.09 ms. Prediction = max(A, B).

**Relative.** R1 = predicted pinned over device = (P + 0.33 x MB) / P, P = the Arkade primary prediction (ms), MB = 10,000 x 50 x 8 / 1e6 = 4.0. Measured: the same probe build with the recorder off (`CB_OFF=1`), device
output against stock pinned output, medians of 3. R2 = 4.02; measured with the original and the register heap PTX (`notes/q15/diffs/knn_anyhit_reg.diff` applied to the same source), the same host binary, K 16, start radius r0, queries = points, 3 runs each,
under `ncu --clock-control none --kernel-name regex:optixLaunch --metrics gpu__time_duration.sum` (TMPDIR set to a private directory). Revision 2.1 (2026-11-24, after the dry run, before any new data): the first text measured the program's
`Total Search Time`, which includes host work and gave 1.29 on the dry run; F138's 4.02 is a launch time ratio, so the measured quantity is the launch time. The sum is over all launches including the small last rounds (F138 summed rounds 1 to 4).

## Order of events (each step is a commit and a push before the next step)

1. `blind_primary.py calibrate`: runs the sample procedures and the BVH dumps (item 4 of the allowed list), writes `model/blind/NAME/calibration_<mapping>_<ts>.json` (raw sample runs, clocks, hashes). Commit and push.
2. `blind_predict.py` (secondary, uncalibrated) and `blind_primary.py predict`: write `predictions_*` and `primary_predictions_*` (including the relative predictions), data hash, rule hash, tool hash. Commit and push.
3. `blind_primary.py measure` and `blind_measure.py`: refuse unless the calibration and prediction files are committed and pushed and the data hash matches. Full runs. Commit and push.
4. `blind_primary.py score`: CPU only. Commit and push.

## Scoring

Per row: ratio = measured / predicted (relative rows: measured speedup / predicted speedup). Reported per version and per mapping: rows inside 0.5 to 2, rms of the natural log ratio (and its exponential),
median absolute log ratio (the F236 figure), worst ratio, missing rows counted as missing. While `model/blind/PASS.md` has STATUS: UNSET the scorer prints no verdict. The pass mark is Jack's and must be committed
before the first calibration file exists.

## Dry runs

A run of the whole chain on a dataset that was measured before (everything we have today) is a DRY RUN: files go to `model/blind/dry_run_NAME/`, every file says DRY RUN, never reported as a blind result.
A dry run tests the tools and the procedures, not the model.

## Revision 2.2 (2026-11-24, after the dry run, before any new dataset): RTNN mode and sample size

The dry run (`model/blind/dry_run_u100000`, files `diag_sample_size_knn_*` and `diag_sample_size_radius_*`) showed two errors in version 2.0 of this rule, both on the known dry run dataset only:
1. The stub build only stubs the radius mode result write (`notes/rebuild/patches/rtnn_stub_radius_tethys.diff`): with `-sm knn` the real and the stub build differ by less than 1.5 percent at every sample size
   including all 100,000 queries, so the callback cost came out as zero. F422 and F424 used radius mode. The RTNN rows (calibration and full measurement, primary and secondary) are therefore radius mode.
2. A 2 percent query sample (2,000 queries) is a launch of about 0.31 ms against a fixed floor of the same size: the real minus stub difference was 1.5 percent of the launch (run to run spread 1.2 percent).
   Difference over real, radius mode, K 50, r 0.064, medians of 5: 2,000 queries 1.5 percent, 10,000 1.7, 25,000 4.0, 50,000 20.7 (spread 2.9), 100,000 21.7 (spread 3.8). The sample is now at least 50,000 queries (all queries if N is
   smaller): the smallest size in that set where the difference is several times the spread. The seed (11) is unchanged. This is chosen from launch sizes, not from any prediction score.
Known limit, not changed (it is the frozen definition of variant S): cb is divided by 1.10 x the mean cube count, not by the candidates that are actually called, so when the sphere holds more than K points the cost per candidate is
under estimated by about C / Ce (here 192 / 93, a factor 2). The dry run's cb is 2.6 to 3.5 cycles per candidate against F424's 9.4 at r 0.05, for that reason and because the radius differs.

## Revision 2.3 (2026-11-25, before any new dataset): variant S denominator, BVH dump allowed, reordering row R3 restored

1. Variant S now divides the callback cost by the called candidates (FROZEN.md, "Revision 1 of variant S"). The dry run had shown a factor 2 under estimate of the cost per candidate from dividing by the cube count.
2. Building and dumping the BVH on the new dataset is allowed before the predictions, without timing (allowed list, item 4). RTNN cannot dump without launching, so the process is killed as soon as the query file is complete and everything it prints is discarded.
3. Row R3 (RTNN unsorted over sorted) is restored, predicted from the two dumps. The measured quantity is the program's `KERNEL queries` event time, `-qs 0 -ps 0` over the defaults, both with `-p 0 -s 0 -m 0 -d 0` in radius mode, medians of 3.
Constants of R3 are frozen in FROZEN.md (F123 and F127 on the 4070 Ti); R3 is therefore also a test of whether that fit transfers to the 4090.


## Revision 2.4 (2026-12-03, tethys, before any new dataset exists): RTNN input is converted to commas and every point is checked; a tool revision, not a model revision

**Reason (F604).** RTNN reads lines with `sscanf "%lf,%lf,%lf"` and ignores the result. On a space separated file it builds (x, 0, 0) without any message. This made nine cells of the fair table wrong, and the blind tools handed the data file to RTNN unchanged, so a space separated blind dataset would have repeated it. Approved by Jack, 2026-12-03.

1. Every non blank line of a dataset file must hold exactly 3 finite numbers, separated by commas or white space, at most 1000 characters. Anything else is refused. (This replaces "3 columns, comma or space"; Arkade still uses columns 1 and 2.)
2. Every RTNN process of the tools reads a comma separated copy of the file (same number text, blank lines dropped), made in /dev/shm and removed afterwards. The CPU replay and the data hash use the source file. TrueKNN and kNN read both forms and Arkade inputs are written by the tool, so they are unchanged and not covered by this check.
3. Before the timed RTNN runs of a step, and on every BVH dump, the points RTNN built (`points.bin`) and the queries it launched (`rays0.bin`) are compared with the source as float32 values, as a multiset (RTNN reorders both). Any difference, a missing dump, or a build that cannot dump: the tool refuses.
4. The load check launch is added to the allowed list under the terms of item 4 there: no timing, output discarded, the process killed through its own handle once the query file is complete. Its dump is deleted at once.
5. `model/priorworks/blind_pipeline.py` (Phase 13) still hands the file to RTNN unchanged. It is one of the frozen model files and is not edited. It is not a blind test tool and must not be run on data that is not comma separated.
6. No constant, form, seed, sample size or scoring rule changed. The model v1 and v2 files are unchanged (v1 hashes verified).

Tool hashes at this revision (first 12 hex digits of sha256; each output file also records the hash of the tool that wrote it):

```
48942e58cd96  model/blind_tools/blind_common.py
7d4aab8d80f2  model/blind_tools/blind_predict.py
191adbef5bd6  model/blind_tools/blind_primary.py
ca2cab327df8  model/blind_tools/blind_measure.py
d100c93d73ea  model/blind_tools/blind_score.py
```

## Revision 2.5 (2026-12-03, tethys, before any new dataset exists): v2 predictions and a density rule; tool additions, no model change

1. `blind_predict_v2.py` commits and pushes model v2's RTNN kNN mode search times (the quantity `blind_measure.py` times, `-sm knn`) at the radius rule of item 1, per K. It checks the v2 hashes in FROZEN.md.
2. `blind_density.py` commits and pushes one call per cell (dataset, K): **RT beats hubs if (99th percentile / median) of the distance to the Kth other point is below T = 3**, else hubs beats RT; median 0 gives no call. 20,000 points, seed 9, kd tree of the whole file. "RT" is the faster of RTNN and TrueKNN, device scope as F247; "hubs" is CLOVER hubs.
3. **Where T came from:** chosen on 2026-12-03 from the six sets of F517, at K 50 only (uniform 1M, dragon, Manuscript 1.1 to 1.5, where RT wins; Porto 1M, Gowalla, Glove 3D 5 to 58). Those sets were looked at after their results were known, so they are not a test of the rule. At K 5 and K 128 the same T is applied without any F517 support, and the fair table already holds a likely exception: Glove 3D K 5, an uneven set at K 50, where RT beats hubs.
4. Order: both run first, before any calibration or measurement of the dataset, and each refuses if a timed file exists. Both measure steps (`blind_measure.py`, `blind_primary.py measure`) refuse without committed and pushed v2 predictions for the same data file, K list and radius.
5. Not covered: no tool here times CLOVER hubs, so the density calls are not scored automatically and nothing makes a hubs run wait for them. `blind_score.py` scores v1 only; v2 ratios are v2 prediction against `measured_*.json`.

Tool hashes at this revision (replace those of 2.4):

```
c3e3aa170a3c  model/blind_tools/blind_common.py
7d4aab8d80f2  model/blind_tools/blind_predict.py
7a6464b719f4  model/blind_tools/blind_predict_v2.py
9218de0ace09  model/blind_tools/blind_density.py
af34f43dde11  model/blind_tools/blind_primary.py
c6e84bf03129  model/blind_tools/blind_measure.py
d100c93d73ea  model/blind_tools/blind_score.py
```

Correction to 2.5, same day, before any v2 prediction file existed: the v2 hash check read the wrong code block of FROZEN.md and refused every run. `blind_common.py` is now `3528088f9c90`.

## Revision 2.6 (2026-12-04, triton, before any blind dataset exists): measurement modes and clock; a tool revision, not a model revision

Approved by Jack, 2026-12-04. **Reason.** (1) `blind_measure.py` timed RTNN only with `-sm knn`, while revision 2.2 says the v1 RTNN rows are radius mode, so its v1 score compared different launches (seen in dry run u100000_v26). (2) On triton some timed runs stayed below the full clock threshold and were used anyway.

1. `blind_measure.py` times every K in two modes and keeps them apart: radius mode (`rows`, scored against model v1's prediction) and kNN mode (`rows_knn`, scored against model v2's committed prediction). `blind_score.py` scores both and refuses a measured file of the old, single mode form. `blind_primary.py measure` already timed its RTNN rows in radius mode and is unchanged in that.
2. Full clock: the threshold is the existing one (lowest SM clock sampled after the first three samples at least 2,400 MHz, `ttu/bench/Base_1/base_common.py`). In both measure steps every run that misses it is repeated, each attempt after the 2 s warm up, at most 4 attempts. A run still below it is excluded from every median and counted in the output; a row with no run left is missing.
3. The calibration procedures (CP-RTNN, CP-TK, CP-ARK) are part of the frozen model and are NOT changed: their runs are not repeated or excluded, their clocks are recorded as before.
4. No constant, form, seed, sample size, radius rule or scoring threshold changed. Model v1 and v2 files and hashes are unchanged.

Tool hashes at this revision (replace those of 2.5 for these files; `base_common.py` is listed because it holds the clock test and, since F539, picks the OptiX library):

```
75df1b3c7cc9  model/blind_tools/blind_common.py
627bbbfc78fb  model/blind_tools/blind_measure.py
fb73569757e8  model/blind_tools/blind_primary.py
5b27310e96be  model/blind_tools/blind_score.py
7d4aab8d80f2  model/blind_tools/blind_predict.py
7a6464b719f4  model/blind_tools/blind_predict_v2.py
9218de0ace09  model/blind_tools/blind_density.py
fc87937e20fe  ttu/bench/Base_1/base_common.py
```

## Revision 2.7 (2026-12-04, triton, before any blind dataset exists): RTNN is timed with clean builds; a tool revision, not a model revision

Asked for by Jack, 2026-12-04. **Reason (F551).** The tools' default RTNN and RTNN stub builds were our lane probe trees with the probe switched off. A switched off probe is not free: those builds are slower than a build without it, so the calibration (real minus stub) and the measured times would both have been of a program that RTNN is not.

1. The default builds of `blind_primary.py` and `diag_sample_size.py` are now `bc.clean_rtnn(K)` and `bc.clean_rtnn(K, stub=True)`; `blind_measure.py` uses them when no `--rtnn` is given. Builds exist for K 5, 50 and 128, real and stub, in `~/thirdparty/blind/rtnn_clean_20261204T203117`.
2. A clean build is the RTNN tree with build compatibility edits, a memory size override, a launch event timer (the `KERNEL queries` line) and host side dumps that act only when an environment variable is set (the BVH and query dumps of items 4 and 2.4, and the result lists). Its device sources equal those of the builds behind the fair table. The stub is the same tree with the one F216 stub line. Recipe: `notes/rebuild/rtnn_clean.sh`. The load check runs on the binary that is timed, as before.
3. Every RTNN build given to a tool is checked (`bc.require_clean`): a binary or a device source holding probe or recorder code is refused. Output files record the binary and device source hashes.
4. Not changed: constants, forms, seeds, sample sizes, radius rule, clock rule, scoring. The model files and their hashes are unchanged. TrueKNN and Arkade procedures still use their recorder builds (the frozen procedures read the recorder); this revision does not cover them.

Tool hashes at this revision (replace those of 2.6 for these files):

```
be63dd811a56  model/blind_tools/blind_common.py
972efa569d98  model/blind_tools/blind_measure.py
aac829c2c8a0  model/blind_tools/blind_primary.py
2309a80b1b72  model/blind_tools/diag_sample_size.py
```

## Revision 2.8 (2026-12-04, triton, before any blind dataset exists): v3 is the primary RTNN row; a revision of which row is primary

Asked for by Jack, 2026-12-04. Model files, constants and hashes are unchanged (model/FROZEN.md, "Revision (2026-12-04)").

1. The RTNN search launch rows are now: PRIMARY model v3 (kNN mode); SECONDARY model v2 (kNN mode), model v1 uncalibrated (radius mode) and the calibration row v1-S (radius mode, procedure CP-RTNN unchanged, expected to clamp: FROZEN.md). TrueKNN and Arkade rows as before.
2. Added to the allowed list under the terms of item 4: `blind_predict_v3.py` builds RTNN's tree on the new dataset with the clean dump build, with no timing, to count nodes, leaf slots and candidates on the CPU.
3. Order: `blind_predict_v3.py` runs with `blind_predict_v2.py`, before any calibration or measurement. Both measure steps refuse without committed and pushed v3 predictions for the same data, K list and radius. `blind_score.py` reports v3 first as PRIMARY; `blind_primary.py score` reports the RTNN v1-S row as secondary.

Tool hashes at this revision (replace earlier ones for these files):

```
407d1b349219  model/blind_tools/blind_common.py
5de1c4780078  model/blind_tools/blind_measure.py
0db40e8ea651  model/blind_tools/blind_primary.py
1882e1646669  model/blind_tools/blind_score.py
48373ab9bafc  model/blind_tools/blind_predict_v3.py
```


## Revision, 2026-12-05 (revision 2.9, triton, before any blind dataset exists): row R2 uses the speedup of the exact kNN programs

Asked for by Jack, 2026-12-05. The text above is kept as written.

**Reason (F563 to F565).** R2's predictor 4.02 (F138) was measured on a growing radius kNN program that is not exact: it stops a query once it has been offered K points. No blind data has been seen: there is no
calibration, prediction or measured file for any new dataset (only dry runs and the `f245_*` sets measured before).

1. **R2 predicted speedup = 3.57** (replaces 4.02). Source: F565 (`model/results_knn_exact.md`, section 4), search launches of the exact program over the exact register heap program, 13.74 / 3.85 ms, medians of 10 warm
   searches, uniform 262,144 points, queries = points, K 16, start radius 0.0125, triton RTX 6000 Ada, GPU 1.
2. The uniform value is taken because F138 was also measured on uniform points. The same table gives **1.28** on Porto (1,000,000 points, 65,536 queries: 12.95 / 10.12 ms). It is recorded here so that the
   choice is visible: the speedup depends on the input by a factor of almost 3, and a dataset independent constant can be expected to miss on clustered data. The row is not changed to depend on the dataset.
3. **The measured quantity of R2 is taken on the exact programs:** both builds stop a query only when K points were offered and the Kth distance is within the radius (`ttu/bench/Knn_3/make.py`, variants `fixed` and
   `fixedreg`). Everything else in R2 is unchanged (ncu sum of the GPU time of all `optixLaunch` kernels, original over register heap, medians of 3, K 16, start radius r0, queries = points).
4. Known differences between where 3.57 comes from and how R2 is measured, not corrected for: F565 timed the launches by wall clock with the stream synchronized, not by ncu; it ran on an RTX 6000 Ada, not on the
   4090; F138 was a 4070 Ti.
5. The tools do not follow this revision yet: `blind_primary.py` still writes 4.02 and measures builds of the inexact program. They must be updated, with their new hashes listed here, before the first calibration;
   a prediction file that holds 4.02 does not count for row R2.

## Revision, 2026-12-05 (revision 2.10, triton, before any blind dataset exists): `blind_primary.py` follows revision 2.9

R2's predicted constant in the tool is 3.57. The measure step builds the exact programs itself, fresh from `~/knn` (`ttu/bench/Knn_3/make.py`, variants `fixed` and `fixedreg`), and records their hashes; the
`--knn-orig` and `--knn-reg` options (old builds of the inexact program) are gone. A new step `r2check` runs only R2's measurement on a known input and writes nothing in `model/blind`. This closes item 5 of
revision 2.9. No other row, constant or procedure changed. Check on the known inputs: `model/results_r2check.md` (uniform 3.54; Porto 1.42, not 1.28).

```
e014e8f3bad6  model/blind_tools/blind_primary.py
```

## Revision, 2026-12-05 (revision 2.11, triton, before any blind dataset exists): coordinate type, preflight, pull before push, clock rows, clamped callback cost; written before the code

Asked for by Jack, 2026-12-05, after the dry run of F574. No blind data has been seen: there is no calibration, prediction or measured file for any new dataset. The text above is kept as written.
No constant, model form, seed, sample size, radius rule or scoring threshold changes.

1. **Coordinates.** `blind_primary.py` uses the rule's own type: float32 values widened to float64, in every step. This is a tool fix, not a change of the rule.
2. **Preflight.** A new step `blind_primary.py preflight` checks everything the later steps need and refuses before a calibration exists. `calibrate` runs it first and stops if it refuses. It checks: the data file (strict reader of item 2.4.1, enough points
   for every K and for the Arkade queries); the coordinate type (the radius of every K, computed as the primary tool computes it, equals the radius in the committed and pushed v2 and v3 predictions); sizes (free space for the sample files and the BVH dumps);
   builds (every program and helper the later steps run exists, RTNN builds are clean, the kNN programs compile, the warm kernel builds, ncu is present and usable, the SM count is known, no frozen file changed, no calibration or dump directory exists already);
   and the RTNN load check of item 2.4 for every RTNN build and K. The load check is the only GPU work that touches the new data: it is item 2.4.4 of the allowed list (no timing, output discarded). TrueKNN, Arkade and kNN are not run on the data.
3. **Pull before push.** Every tool that commits merges origin/main (never a rebase) before it pushes, and refuses if the merge does not succeed.
4. **Clock.** A warmup kernel runs before every timed run of the measure steps (as the tools already did; now part of the rule). A run that misses the full clock threshold is repeated as before, at most 4 attempts. **If the last attempt still misses, it is kept,
   used in the median, and counted and flagged in its row.** No run and no row is dropped for the clock. This replaces the exclusion in items 2 of revision 2.6.
5. **Clamped callback cost.** If the measured real minus stub difference gives a callback cost of zero or less (it would clamp to 0), the calibrated row (v1-S) of that K is marked **invalid**: no primary calibrated prediction is written for it.
   Invalid rows are counted separately in the scores, never as a pass. The uncalibrated and relative rows of that K are not affected. This replaces cbS = max(0, ...) and the expectation of F555 that the row is reported as the clamped form.

## Revision, 2026-12-05 (revision 2.12, triton, before any blind dataset exists): CP-RTNN compares two builds that traverse the same way; written before the tool code

**Cause found.** The real radius program ends a ray at its K th neighbor. The F216 stub returns before it counts neighbors, so its rays never end early: it is not "traversal and calls unchanged". On Porto 1M (1,000,000 points, K 50, r 0.00527149, the CP-RTNN sample of
50,000 queries, RTX 6000 Ada, GPU 1) a sampled query's box holds 30,427 points on average, the real program calls about 62 of them and the stub calls them all; "time search compute" (median of 3) was real 7.05 ms, stub 65.31 ms. On 100,000 uniform points
(box 192, called 92) real 0.346, stub 0.359 ms. A build of the real program with only the termination removed took 105.36 ms and 0.437 ms.

**Change to CP-RTNN.** T_real is replaced by T_cal, the time of the **calibration build**: the clean real build with only the termination removed (the distance check and the writes of the first K neighbors stay). The stub is unchanged. Both now visit every point of the box, so
cbS = (T_cal - T_stub) x 1e-3 x SM x 2.5e9 / (nq x 1.10 x **mean box count** of the sampled queries), and d_S = cbS - 1.0110154. A value of zero or less marks the row invalid (revision 2.11). The prediction form, seed, sample size and radius rule are unchanged,
and full runs still time the clean real build. This replaces the denominator of revision 2.3 (called candidates).
Calibration builds: `k5_cal`, `k50_cal`, `k128_cal` beside the clean builds (same recipe, tree `rt_cleancal`).

**Known limits.** The cost is now averaged over all box points, of which at most K per query write a result, so on dense data it is lower than the cost of a call in the real program. The constant 1.0110154 was measured with the F216 pair and is not remeasured.

Tool hashes after the code of revisions 2.11 and 2.12 (replace earlier ones for these files):

```
ebd4f1f456a4  model/blind_tools/blind_common.py
db8e6bd2f0f0  model/blind_tools/blind_measure.py
b6cb1f8f5456  model/blind_tools/blind_primary.py
b246dd603a84  model/blind_tools/blind_score.py
```

## Revision, 2026-12-05 (revision 2.13, triton, before any blind dataset exists): row R2 has no round cap; written before the code. Revision 2.12 is confirmed by Jack.

Asked for by Jack, 2026-12-05. No blind data has been seen. The text above is kept as written.

**Reason (F578).** Our kNN programs stop after 15 rounds. On Porto 1M with queries = points one query was still unfinished then (its 16th neighbor lies beyond the radius of round 15), so R2 timed a search that was not complete.

1. Both programs of row R2 (original heap and register heap, exact builds) **run until every query has finished**. No round cap. A build still stops with an error if the radius stops being finite, and the process timeout is unchanged.
2. Nothing else of R2 changes: constant 3.57, K 16, start radius r0, queries = points, ncu sum over all `optixLaunch` kernels, medians of 3.
3. The measure step and `r2check` report, per build, the rounds used and the GPU launch time of the rounds after the 15th (median over the runs).
4. The 2.12 text above (calibration build without termination against the stub) is confirmed.

Tool hashes after the code of revision 2.13 and the move of the private BVH dumps from home to local scratch (outside git; `BLIND_DUMPS` overrides the location; calibration files record only the dump directory's name; a tool change, not a rule change):

```
4375b22de879  model/blind_tools/blind_primary.py
7261feb36c00  ttu/bench/Knn_3/make.py
```

## Revision, 2026-12-05 (revision 2.14, triton, before any blind dataset exists): the TrueKNN round lines are all parsed; a tool fix, not a rule change; written before the code

**Bug.** The tool's parser of the recorder's round lines accepted a radius made of digits and dots only. A radius below 1e-4 prints in exponent form, so those rounds were silently dropped, in the CP-TK calibration and in the full measurement. On Porto 1M (K 16, r0 7.62939e-06)
rounds 1 to 4 of 20 were lost: the measured sum was 60.1 instead of 73.2 ms, and the calibration divided the callback cycles of rounds 5 to 18 of the sample by the replay box hits of rounds 1 to 14. 100,000 uniform points are not affected (all radii above 1e-4).

1. The parser reads any radius number. The rule already says "sum over all rounds".
2. A run whose parsed rounds are not exactly 1 to n, n the number of rounds the program itself reports, is refused.
3. No constant, form, seed or scoring change. The dry run files written before this revision stay as they are and their TrueKNN Porto row is wrong.

Tool hash after the code of revision 2.14:

```
943aa5e3f288  model/blind_tools/blind_primary.py
```

## Note, 2026-12-05 (triton; a note, not a revision: nothing changes): the Porto outlier in row R2

Written before any blind dataset exists. Row R2 stays as in revision 2.13. On Porto 1M with queries = points the measured quantity is dominated by ONE outlier query: the search needs 21 rounds, and rounds 16 to 21
are 379 of 440 ms (original) and 388 of 420 ms (register heap) of the launch sum (F580), giving R2 1.05 against the predicted 3.57. F640 (tethys) found one query there that is offered about all 1,000,000 points.
A dataset with such a point can be expected to miss R2 for this reason. The row's queries are not changed: choosing them after seeing this would be tuning.

## Revision, 2026-12-05 (revision 2.15, triton, before any blind dataset exists): row R3 features use a replay that ends a ray after K sphere hits; a feature fix, constants unchanged

**Bug.** The CPU replay behind R3 (model/replay) never ended a ray. The program ends a ray after K sphere hits (F116), and the primary prediction already uses that. On Porto 1M (K 50) the replay counted 30,226 primitives per query where the program tests about 1,000, so the form gave 169,000 cycles per query against about 5,500 measured, and the ratio was 1.005 by construction (the order term was 1 percent of the total). The dry run measured 2.18. See F587, model/results_r3_porto.md. The reason for this revision is F116 and the absolute mismatch, not the 2.18.

1. `replay_aabb` and `reuse_aabb` take the environment variable KCAP (0 or unset: off, output byte identical to before); with KCAP = K a ray ends after K sphere hits in traversal order. `blind_primary.reorder_features` sets KCAP to the row's K.
2. Form and constants of R3 are unchanged (FROZEN.md). The F127 fit used untruncated features on datasets where the ball holds about K points; there the change is small (100,000 uniform, K 50: 1.295 to 1.272).
3. **Not fixed, stated:** capped, Porto R3 is 1.002 against 2.18 measured. The form has no term for where the candidate points sit in memory. R3 is expected to miss again on a dataset whose balls hold many more than K points. The row stays in the score.
4. Dry run files written before this revision stay as they are (R3 1.005).

Tool hashes after the code of revision 2.15:

```
4007bb307871  model/blind_tools/blind_primary.py
d2012547893a  model/replay/replay_aabb.cpp
746f1e8281d4  model/replay/reuse_aabb.cpp
```

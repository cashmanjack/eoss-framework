# Predictions: clean RTNN builds, rescoring, blind tools, matched launch protocol (2026-12-04, before any build or run of these)

## Read from code and binaries before predicting (not predictions)
- The CLOVER fair table (F245, F247, F516) and F248, F249, F517 were timed with builds from our tree `pw/rt`: compatibility edits and a memory size override only. The plain binaries hold no dump, probe or recorder strings. So the 24 cells did NOT use probe builds.
- v2 and v3 were scored (v3: fitted) on those cells. v1 and v2 share the constants 110 and 4.9, fitted (F127) on RTX 4070 Ti launches of a recorder build with its recorder switched off.
- The blind tools default to the lane probe build with its probe switched off.

## A. The 24 cells with a freshly built clean RTNN (compatibility edits, launch event timer, host side dumps that act only when an environment variable is set; no device code change)
Same flags, radii, data and device scope (sort + geometry + search compute, median of 3). The table's own binaries run beside it in the same session.
- A1: new clean build over the table's binary today: 0.97 to 1.03 in search time on all 24.
- A2: the table's binary today over the table value (2026-11-18, older driver on 15 cells): 0.95 to 1.05 on all 24.
- A3: hubs fastest or within 2 times stays 16 of 24; no RTNN against hubs winner flips.
- A4: over EVERY query: lists exact for every query whose true Kth other point is within r; exact share over all queries 98.5 to 99.4 percent.
- A5: the lane probe build (switched off) over the clean build, K 50 cells: 1.05 to 1.5 in search time.

## B. Frozen models, nothing refitted
- B1: mean absolute ln error of v1, v2, v3 on the clean times differs from that on the table values by less than 0.02.
- B2: on the 12 F127 launch configurations (here on the RTX 6000 Ada, not the 4070 Ti), the recorder build with the recorder off over the clean build: median 1.00 to 1.10.

## C. Blind tools on the clean build, dry run again
- C1: the dry run completes.
- C2: CP-RTNN real time is 0.6 to 0.85 of the last dry run's 0.480 ms; the callback cost cbS stays within 0.7 to 1.3 of 6.84.

## D. Matched launch protocol (uniform, Porto, Gowalla, Glove 3D; file and RTNN order)
First launch = the program's first launch in its process, timed. Warm = median of later launches in that process. Both over 5 processes. "Spin" = a plain CUDA kernel busy on all SMs for 50 ms right before the first launch.
- D1: as is, first over warm: ours 1.3 to 2.2; our OptiX program 1.3 to 2.5 when its true first launch is timed (so far an untimed launch hid it); RTNN 1.2 to 1.8.
- D2: with the spin, first over warm is at most 1.2 for all three on most inputs: the cause is the GPU clock dropping during host set up.
- D3: one 32 query launch of our kernel after the spin changes our first launch by less than 5 percent.
- D4: the spin changes no warm median by more than 5 percent.

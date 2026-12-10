# F727: how many warps and rays are in flight in one TPC's RT unit (2026-12-09, triton, RTX 6000 Ada GPU 1)

Predictions: model/predictions_inflight.md. Tools: ttu/bench/Inflight_1 (run.py, summary.py). Checked builds, stage 0 gate before stage 1, one warp hit and miss rays first, every result checked against OptiX (0 wrong), no fault, no hang.

## Method
Every lane traces the same ray, which enters boxes and hits nothing: par:64:s (64 triangles, BVH 5,504 bytes) and par:256:s (256 triangles, the 17 KB BVH of F50 and F505). Warps per SM W on (a) SM 0, (b) SMs 0 and 1 (one TPC), (c) SMs 0 and 2 (two TPCs, control).
- Steady state (main numbers): persistent kernel that stores nothing per ray, 512 rounds per lane, ray loads and BVH in L1, SM clock 2,685 MHz, 3 processes, median. Register budget limits it to W <= 21.
- One shot: barrier start, one query per lane, per warp clocks, L1 cold and L2 warm, W up to 32.
"Round" is the time per query per warp (W x SMs x 32 / rate): by Little's law it is the loaded latency, so it is derived from the rate, not a separate clock.

## par:64:s, steady state (rays per SM clock; round in SM cycles)
| W per SM | 1 SM rate | round | TPC pair rate | round | two TPCs rate | pair / 1 SM | two TPCs / 1 SM |
|---|---|---|---|---|---|---|---|
| 1 | .00579 | 5,523 | .01009 | 6,340 | .01138 | 1.74 | 1.96 |
| 2 | .01076 | 5,949 | .01474 | 8,685 | .02145 | 1.37 | 1.99 |
| 4 | .01778 | 7,201 | .01866 | 13,717 | .03518 | 1.05 | 1.98 |
| 6 | .01750 | 10,971 | .01920 | 20,002 | .03441 | 1.10 | 1.97 |
| 8 | .01783 | 14,359 | .01920 | 26,668 | .03557 | 1.08 | 2.00 |
| 12 | .01918 | 20,024 | .01921 | 39,987 | .03835 | 1.00 | 2.00 |
| 16 | .01918 | 26,698 | .01921 | 53,315 | .03835 | 1.00 | 2.00 |
| 20 | .01918 | 33,369 | .01921 | 66,641 | .03835 | 1.00 | 2.00 |

## par:256:s (17 KB), steady state
| W per SM | 1 SM rate | round | TPC pair rate | round | two TPCs rate | pair / 1 SM | two TPCs / 1 SM |
|---|---|---|---|---|---|---|---|
| 1 | .00251 | 12,768 | .00408 | 15,682 | .00500 | 1.63 | 1.99 |
| 2 | .00414 | 15,477 | .00479 | 26,727 | .00828 | 1.16 | 2.00 |
| 4 | .00524 | 24,447 | .00538 | 47,569 | .01045 | 1.03 | 2.00 |
| 6 | .00536 | 35,792 | .00537 | 71,505 | .01073 | 1.00 | 2.00 |
| 8 | .00538 | 47,576 | .00537 | 95,337 | .01076 | 1.00 | 2.00 |
| 12 to 20 | .00537 | 71,502 to 119,182 | .00537 | 143,001 to 238,356 | .01073 | 1.00 | 2.00 |

## One shot, measured per warp clocks (median, SM cycles, L1 cold), 1 SM / TPC pair
| W | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| 64 tri, 1 SM | 9,248 | 9,942 | 11,868 | 14,377 | 17,544 | 17,738 | 23,195 | 31,196 | 37,329 |
| 64 tri, pair | 9,771 | 11,224 | 16,721 | 17,196 | 23,201 | 30,414 | 36,928 | 51,122 | 65,016 |
| 256 tri, 1 SM | 29,196 | 31,056 | 35,593 | 43,485 | 54,250 | 54,776 | 77,204 | 102,132 | 126,752 |
| 256 tri, pair | 30,748 | 34,955 | 53,386 | 54,190 | 77,265 | 101,783 | 126,981 | 175,677 | 225,025 |
One shot rates (all warps one query, so partly transient) reach .0179 (64 tri) and .0051 (256 tri) at W = 32, 93 and 95 percent of the steady plateau.

## Answer
- One TPC has one limit: two sibling SMs deliver exactly what one SM does at saturation (1.00), two TPCs 2.00.
- Plateau: .0192 rays per clock per TPC on 64 triangles (52 clocks per ray), .00537 on 256 (186 clocks per ray).
- Knee, one SM alone: 4 warps (128 rays) give 93 percent (64 tri) and 98 percent (256 tri); 100 percent at 12 warps (64 tri, a small step from .0178) and 6 warps (256 tri).
- Knee, sibling pair: 4 warps per SM give 97 and 100 percent. The same total warps do less when split over two SMs (4 warps: 1 SM .0178, 2 + 2 .0147; 256 tri .00524 against .00479). Not explained.
- Rays in service at the plateau (rate x one warp unloaded round): 107 rays, 3.3 warps (64 tri); 69 rays, 2.1 warps (256 tri). This is a bandwidth delay product, not a slot count: all 1,024 lanes of an SM are accepted (F90) and the extra ones wait.
- Beyond the knee the round time grows in proportion to W.

## Predictions
Held: exactness, unit rate pair 1.00 to 1.15, two TPCs 2.0, 256 tri rate 3 to 4.5 times lower (3.6), 90 percent knee (W 4 and W 2 to 4), rays in service on 64 tri (107, predicted 100 to 300). Missed: sibling knee at half the W per SM (it is at the same W); rays in service on 256 tri (69, predicted 70 to 130); one warp one shot 9,248 cycles (predicted 4,000 to 9,000; the L1 warm round is 5,523).

## Slips
First builds timed a cold L1 only (a two session variant failed the sequence checker, not forced); ray file size stopped the first sweep before W = 2; the first steady sweep crashed in the analysis (clock mean 0 on long launches); one window (64 tri, 1 SM, W = 1, process 0) read a 1,448 MHz clock and a rate 1.8 times the other two, the median ignores it.

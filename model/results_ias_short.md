# Short IAS group CH1 (Task 1 part B) (2026-12-30, triton GPU 1 RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_ias_short.md (committed first). Code: ttu/bench/Cctl_1/ias_variants.py (ch1), ias_run.py (gate, go, thr), check_seq.py (variant CH1 by exact hash). Raw (private): /dev/shm/iaswv.
CH1 = the IAS group (fuse 15) without the three stores predicated off on our ray path (0x100, 0x180, 0x190): fuse count 12, stores 0, 0x40, 0x50, 0x80, 0x200, GO, the six loads in the base order, CLOSE on the last load unpredicated and unmoved, three NOPs at the end. check_seq passes it by its exact hash (the base passes in full; the edited instructions are exactly the approved edit; the group is checked separately: shape, fuse 12 = the 12 TTU slots that follow, one CLOSE, bit 72 only on TTUOPEN, no TTU after). Stage gate: the unchanged IAS stage 0 build (twin) ran hit (tri1) and miss (par:1024:s) first and wrote the marker. Then one warp under timeout -k 2 30, GPU idle.
## Exactness (one warp, 32 lanes)
Hit ray and miss scene: every result column equal to the full group's (no differing column on either ray), lanes agree. No fault, no hang.
## Launch time (cuda events; the IAS builds have no loop mode and no readable clock columns, so one session per warp)
One warp: hit ray 0.0061 (full) and 0.0063 ms (CH1), miss scene 0.0461 and 0.0463 ms. Many warps, hit ray, 8 warps per block, median of 29 launches, 5 launches processes alternating order (the host takes at most 1,024 blocks):
| blocks (warps) | full group | CH1 | CH1 over full |
|---|---|---|---|
| 142 (1,136) | 0.0941 | 0.0935 | 0.99 (3 rounds) |
| 568 (4,544) | 0.3423 | 0.3419 | 1.00 |
| 1,024 (8,192) | 0.6488 | 0.6506 | 1.00 |
(ms; 1,024 blocks = 262,144 sessions of one ray per lane in 0.65 ms.) The two groups are the same speed to within 0.3 percent at every size; the spread over the five rounds is as large as the difference.
## Reading
The three stores that are predicated off cost nothing measurable: dropping them (and three slots of the fuse count) changes neither the answer nor the time. The group's cost is in the executing stores, the GO and the loads. Not compared with F591's GAS number (22.3 cycles per ray), as asked.
## Predictions scored
C1 held. C2 held (exact on both rays). C3 held on the miss scene; the hit ray saving of 0 to 5 percent did not appear (0.0061 against 0.0063, noise). C4: the 55 percent guess (0 to 5 percent faster) MISSED; the 35 percent guess (no difference beyond noise) is what happened.
## Limits
One GPU and driver; hit ray only for the many warp launches; launch time, not cycles; one stack of 1,024 blocks at most.

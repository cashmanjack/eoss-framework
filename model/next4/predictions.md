# F424 on clean RTNN, BarnesHut arrays, instance cost: predictions (2026-12-04, tethys, RTX 4090 GPU 1; written before any run)

## 1. F424 rerun (u100000, K 50, radius mode, r 0.05 and 0.025; clean builds k50 and k50_stub; same formula and constants)
Old: stub/full 0.48 and 0.58; calibrated kernel/prediction 1.27 and 1.09 (search compute/prediction 1.52 and 2.28).
- C1: clean stub/full is 0.7 or more at both radii. (60 percent)
- C2: the calibrated cost is under 5 cycles per candidate at both. (60 percent)
- C3: calibrated clean kernel/prediction is farther from 1 (in log) than the old value on at least one radius. (55 percent)
Known weakness: in radius mode the real program ends a ray after K hits and the stub does not, so the two do not do the same traversal.

## 2. RT-BarnesHut: the four global arrays sized to the input
- B1: whole process time falls by 1.6 to 2.2 s at 100,000 and at 1,000,000 bodies. (70 percent)
- B2: forces bit identical to the unchanged build, every body. (85 percent)

## 3. Instance levels (OptiX only; one triangle; L single instance levels above it; L = 0, 1, 2, 3, 4, 8; identity and rotating transforms; hit and miss rays; same pipeline flags (any graph) for all L)
- I1: at one warp, level 1 adds under 15 percent to a trace with no instance. (60 percent)
- I2: level 2 adds more than 3 times what level 1 adds (deeper graphs leave the hardware path). (75 percent)
- I3: from level 2 on, each level adds a constant amount within 25 percent. (60 percent)
- I4: a rotating transform costs under 10 percent more than identity at the same L. (55 percent)
- I5: at saturation the added cost per level beyond 2, in cycles per trace per SM, is under a fifth of the one warp latency per level. (70 percent)

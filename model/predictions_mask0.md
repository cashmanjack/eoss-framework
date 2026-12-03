# Predictions: ray mask 0 on our own sequence (2026-12-03, triton, GPU 1, written before these runs)
Known: F190 (mask 0 hits on a single GAS), F192 (OptiX rejects mask 0 in software), F195 (the unit ANDs ray and instance mask in the instance level group), F529 (mask 0 on opaque geometry: candidates instead of a committed hit).
The mask byte sits in two places in each of our two flag stores: A = top byte of word 0, B = bits 23:16 of word 2. Only data words and the host's instance mask change. Single GAS: A, B in {00, 01, FF} all nine pairs, plus A = B in {02, 0F, 80}; opaque and non opaque; clus:16 and layers:1:8; candidate loop; one lane first. Instance level (IAS) group: instance mask FF, 0F, 00; ray mask (A = B) FF, 0F, F0, 00; opaque and non opaque; one warp, one session.
M1 Reproduced: A = B = 00 gives candidates for every triangle on opaque geometry, and the usual candidates on non opaque. (95 percent)
M2 A = B nonzero (01, 02, 0F, 80, FF): opaque commits the closest hit in one session. (85 percent)
M3 Which byte does it: B = 00 alone (A nonzero) gives candidates; A = 00 alone commits. (55 percent; the other way round 30 percent.)
M4 IAS, matching masks: opaque commits, non opaque candidate; no overlap, including ray mask 00: miss. (80 percent)
M5 IAS, instance mask 00: miss for every ray mask. (80 percent)
M6 Never a fault or hang. (95 percent)

## Addendum (written after the single GAS runs, which showed that only byte B matters there, and before any instance level run with A != B)
Instance mask 0F, opaque and non opaque, (A, B) = (F0, 0F), (0F, F0), (00, FF), (FF, 00).
M7 Byte A is the one ANDed with the instance mask and byte B only decides commit or candidate: (F0,0F) miss, (0F,F0) hit, (00,FF) miss, (FF,00) hit as a candidate even on opaque. (50 percent; B being the ANDed byte instead, with these four reversed, 35 percent.)

# Results: pending list overflow (2026-12-04, triton, GPU 1). Predictions model/predictions_pend1.md. Driver ttu/bench/Pend_1/run.py (read, fit)
No fault. 108 trees, stage 0 first. Raw notes/pend1 (private).

## Resume words
In 96 of 96 chain and star trees (1 to 6 levels, 1 to 12 child nodes per level, continuation first or last), and in the 12 child root trees, the climb bit (bit 31 of the first returned word) appears exactly when more than THREE nodes would be pending at some point. Pending = (K - 1) times the levels when the continuation is visited first, K - 1 when it is visited last. Up to three, the listed words alone rebuild everything that remains. Above three, list plus climb (F524) rebuilds every answer of the chain trees.

## Warm timing, one level (root with K entered child nodes)
cycles: 721, 766, 806, 847, 1004, 1094, 1191, 1288, 1395, 1463, 1531, 1599 for K = 1..12
steps: 45, 40, 41, then 157, 90, 97, 97, 107, 68, 68, 68
The jump is at the fifth child, where the fourth node would have to wait: the same place the climb bit appears. A root with 12 child nodes of which K are entered gives identical numbers, so child nodes the ray misses cost nothing.
After the first overflow each further sibling costs about 28 to 67 more than a node (40). Re reading the parent on the way back would explain that; NOT shown directly.

## Deeper chains
Per level cost grows by 55 to 130 per extra sibling and is not linear in depth in several trees (continuation last, K = 3, six levels: 1,923 cycles where the same node count at 40 each gives about 1,400, while its words never need a climb). Not explained.

## Predictions
P6 held. P1, P3, P5 MISSED: one level of five children already overflows, and the overflow matches the cost jump of F532. P2 missed as worded: onset depends on the total pending count (levels times K - 1), not on levels alone. P4 held for one level only.

## Limits
The words show what the unit hands to software at a candidate; that its internal list has three entries is the reading, not a measurement of hardware storage. Custom primitive nodes, equal entry distances, one warp, identical lanes. Whether leaf entries share the three places was not varied.

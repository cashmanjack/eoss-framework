# Predictions: pending list overflow (2026-12-04, triton, GPU 1, written before these runs)
Going in (F532): warm stars cost about 40 per extra sibling node up to four, then more (steps 68 to 157). Idea to test: a pending list of about three entries overflows.
Driver ttu/bench/Pend_1/run.py. Every child box holds the ray origin, so children are visited in slot order. Chains of M levels with K child nodes per level (K = 1..12), the continuation FIRST (work stays pending on every level) or LAST (at most one level pending); and a root with 12 child nodes of which K are entered. Warm timing (second session), one warp, nothing hit. Then the same trees with every side leaf hit, logging the resume words after every candidate.
P1 One level, root with K entered child nodes (M = 1): the returned words never need climbing for any K from 1 to 12 (one root cursor names all later siblings). (60 percent)
P2 Continuation first, M >= 4, K >= 2: climbing (bit 31 and the list alone failing) appears, and its onset depends on the number of LEVELS with pending work, not on K. (60 percent)
P3 Continuation last: no climbing needed at any K. (70 percent)
P4 Timing, continuation last: the step per extra sibling is about 40 up to K = 4 and larger after, as in F532 (the shape depends on siblings under one node, not on pending levels). (60 percent)
P5 Therefore the jump after four siblings is NOT explained by the overflow seen in the resume words. (60 percent)
P6 Non entered child nodes cost little: root with 12 child nodes, K entered, has the same step shape as the K child star within 15 percent from K = 2 up. (55 percent)
Limit known beforehand: the words show what the unit hands to software at a candidate, not its internal list.

# Cause of TrueKNN's wrong lists and the fix: predictions (2026-12-05, tethys, RTX 4090 GPU 1; written before any run of this task)
Known from source (our port and the original, vani-nag/OWLRayTracing s01-trueknn at d50b109, same code): a query stops once K distinct points have been offered; neither program compares the Kth distance with the radius. Inputs of F635: 1,000,000 uniform 3D points and 1,000,000 Porto points, queries = points, K 5 and 50, +x.
- C1: at least 99 percent of wrong lists in every cell have a Kth listed distance above the radius of the round the query stopped in. (95 percent)
- C2: no wrong list has its Kth distance within that radius. (80 percent)
- C3: some right lists also have the Kth above the radius (right by luck). (85 percent)
- C4: the fix (a query stays active until its Kth distance is within the round's radius) gives 0 wrong lists in all four cells. (85 percent)
- C5: the fix adds at most 2 rounds in every cell. (60 percent)
- C6: whole search time (tree build and round loop, warm, median of 10), fixed over original: between 1.0 and 1.5 in all four cells. (55 percent)

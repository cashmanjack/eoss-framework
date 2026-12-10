# MortonOpt_1 task 4 predictions: Rungholt, coherent bounce rays (written 2026-12-09 after task 3, before any Rungholt run of these kernels)

Workload: Rungholt (6.7 M triangles), 5,730,048 depth 3 bounce rays from a camera in pixel order (F440 set), closest hit. Arms: natural order (OptiX and our indexed kernel) and the best 6D key of task 3 (octahedral k=2 below origin b=4, 16 bits), with the 3D 16 bit key beside it. F440: OptiX natural trace 1.00 ms, Morton end to end 3.08 ms.

- S1 (85): exact (ties of equal t allowed).
- S2 (80): the 6D indexed pipeline is slower than natural order end to end, in both output variants.
- S3 (60): by a factor of 1.2 to 2.5 against our natural order.
- S4 (60): the sorted trace itself is not faster than natural order (random ray reads against already coherent traversal).

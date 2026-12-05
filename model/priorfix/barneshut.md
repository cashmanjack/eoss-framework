# RT-BarnesHut: time breakdown of one force step (2026-12-04, tethys, RTX 4090). Measured only, nothing changed
Stock binary, 5 runs each, medians. Wall split by the arrival time of the program's own output lines (stdbuf), force timer cross checked with an nsys CUDA trace. Driver ttu/bench/RTNN_fix/run.py (bh, bhlines), raw /dev/shm/priorfix only.

| part (seconds) | 100,000 bodies | 1,000,000 bodies |
|---|---|---|
| before main prints its first line | 2.09 | 2.07 |
| read the input file | 0.08 | 0.82 |
| bounding box and Z order sort | 0.07 | 0.83 |
| tree build, depth first order, ropes, OptiX scene and pipeline setup, force launch | 0.26 | 0.49 |
| of which the force launch (program timer) | 0.008 | 0.051 |
| teardown after the last line | 0.27 | 0.27 |
| whole process | 2.77 | 4.47 |

- The force launch is 0.3 and 1.1 percent of the process. In the trace the GPU kernel time is 5.6 and 50 ms.
- The largest part is before main: the program creates its OWL context and module in global initializers (hostCode.cu lines 92 and 93). That 2 s was not split further (context, module compile, library loading).
- The program's own "Execution time" (0.25, 0.30 s) leaves out the part before main, input, sort and teardown.

## Predictions
- H1 (force under 5 percent) held.
- H2 (CPU work over half at 1M) MISSED: input, sort and tree through setup are 2.14 s of 4.47 (48 percent), and that includes some GPU setup.
- H3 (fixed setup largest at 100k) held, with the caveat that the part before main was not split.

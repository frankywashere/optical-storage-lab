# Faster correction for light spilling into nearby marks

**The same neighbourhood calculation took 1.001 seconds instead of 1.949 seconds on the Apple M5.** That is 1.95 times as fast for this part of the decoder. We checked 44,892,288 output numbers from 293 updates. Each matched the original calculation down to the last bit of the stored floating-point number.

Think of overlapping flashlight beams aimed at a line of marks. To judge one mark's brightness, the reader estimates how much each nearby mark contributes. It repeats that calculation as it becomes more confident in the surrounding marks.

The [new calculation](neighbours.c) handles eight target positions together. It keeps the order of the sums for each target. The [row adjustment](predict.py) reuses two values the neighbourhood calculation already computed. We left the laser, recording assumptions, number of shades, error checks and optical measurements unchanged.

## What we timed

We used the [larger five-pulse file](../region_next/README.md), with six strips per layer. Strip numbers 0, 73, 142, 215, 286 and 359 span the recording region and both halves of the paired measurements. The first scan has six passes on layer 1 and ten on the other layers. The decoder has 16 rounds before its final check.

| Layer | Timed updates | Original time | New time | Accepted packets |
|---|---:|---:|---:|---:|
| 0 | 63 | 0.439 s | 0.234 s | 54 / 54 |
| 1 | 68 | 0.456 s | 0.224 s | 54 / 54 |
| 2 | 79 | 0.479 s | 0.245 s | 40 / 54 |
| 3 | 83 | 0.575 s | 0.298 s | 44 / 54 |

The [benchmark](benchmark.py) calls each implementation with the same inputs during the initial decode, alternating which one goes first. It skips the first update on each layer for timing, checks all outputs for exact equality and passes the new output back into the decoder. All 192 accepted packets matched the expected data and the earlier replay. The other 24 packets still needed repair or another scan. This experiment stops before either step.

The [timings](paired.csv) include neighbourhood prediction and row correction. They exclude compilation, fitting, sensor alignment, other decoding steps and the comparison itself. They were measured on one worker during other simulations, so absolute times may vary. This change only saves processing time. It leaves projected capacity and laser travel unchanged.

## Reproduction

Run these from the project folder. The first command checks the stored measurements and [packet digests](accepted.csv) against the independent replay. The second reruns the comparison on the stored optical readings and replaces both CSV files with local results.

```sh
python3 -B kernel_next/audit.py
python3 -B kernel_next/benchmark.py
```

The benchmark needs Clang and the [project's numerical packages](../shape-requirements.txt). Each worker compiles the C source once into a temporary library with floating-point contraction disabled. To use it in a reader with the project root on its Python path, import `area_rx` first, then use `from kernel_next.predict import refine` in place of the row correction import. The wrapper checks the neighbour indices against the fitted model before using the faster path. It falls back to the original correction if the required compiler, geometry or array format is unavailable.

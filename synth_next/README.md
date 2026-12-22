# Faster simulated sensor readings

[The optimized simulator](sensor.py) generated the same readings in **6.27 seconds** as the reference did in **9.01 seconds**. That is 1.44 times as fast on this sample. This change saves time running experiments. It leaves the number of laser passes and the time spent decoding files unchanged.

Picture taking several photographs of a moving page. Some of the camera wobble repeats from one photograph to the next. The simulator computes that part once and reuses it. Every photograph still gets its own starting offset, speed error, photon noise and detector noise.

## What changed

The [reference simulator](../region_next/area_rx.py) builds full intermediate arrays for timing, moving the signal, registering it and shifting alternate rows. The new version combines timing and interpolation in one loop. It finds the same four markers with the same detector, then combines registration, the alternate-row shift and summation in another loop.

One detail matters here. The reference takes a single look per call with a fixed phase. Both sine-wave terms have the same array shape, so both receive that same phase. The optimized version uses one sine wave, preserving both weights and advancing past both original random draws. It keeps the original Poisson and Gaussian random generators. The optimization applies to paired 24-row windows at normal simulated scan speed. Slowed scans use the original implementation.

## What was checked

We used a saved pair of 12-row strips from each layer of the simulated three-pulse write. Pairs 0, 59, 118 and 177 sample different places in the region. Each sensor first took 64 looks, then added 80 to reach 144. The two viewing positions split those counts equally. In all, each implementation simulated 576 passes. Both versions gave identical 64-bit running sums, 32-bit averaged outputs and zero measured timing slips at both checkpoints on all four layers.

The [timings and array checksums](benchmark.csv) cover one warmed trial per case. The versions alternated which ran first. Timings include loading each input view, generating noisy measurements and aligning and averaging them. Other experiments shared the machine. The exact speedup may vary, and the four test pairs do not cover the full disc.

## Reproduce

The fixture folders contain the input views and calibration labels used to initialize the sensors. No payload files are needed. From the project root, use the first command for a quick two- and four-pass comparison. The second replays all 576 passes in both versions and compares against the saved checksums. The third repeats the alternating benchmark without replacing its saved results.

```sh
python3 -B synth_next/audit.py
python3 -B synth_next/audit.py full
python3 -B synth_next/bench.py
```

[Full replay check](audit.txt) · [Benchmark source](bench.py) · [Acquisition check](audit.py)

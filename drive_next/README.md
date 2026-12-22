# Can changing the write pulses rescue the 475.21 GB layout?

This is a short simulation of the [475.21 GB format](../robust_next/README.md) under 25% higher random writing errors. No physical disc or drive was tested. The aim was to improve the reader's margin while keeping the same 405 nm optical model, 143 nm spacing along the track, 160 nm between rows and eight shades including blank.

## What changed

Think of a grey paint chart with eight swatches. If some of the swatches blur together when printed next to each other, it might help to change the gaps between those shades. A larger exponent moves the intermediate shades closer to blank and spreads out darker ones. It leaves the darkest target and the blank unchanged for a fixed contrast cap. I also tried making the darkest shade deeper and changing the pulse length.

The power calibration measures a separate response curve for each row type. For shade number *k* from 1 to 7, we ask for a reflectance drop of `min(0.16, maximum measured drop) × cap × (k / 7)^exponent`, then interpolate on the measured curve to get a write command. The cap sets a fraction of the available contrast. The electrical power needed to reach that target depends on the coating. Every variant gets the same calibration budget. The [pulse model](../paired/thermal.py) is rebuilt at each changed duration with the original 2 ns reference power, 8 nm spatial grid, 25 ps integration step and duration offsets sampled every 15 ps over ±120 ps. Model parameters describe plausible coatings and carry no guarantee of matching commercial media.

## Screening

| Recipe | Pulse length (ns) | Contrast cap | Exponent | Mean bit score |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 2.00 | 70% | 1.18 | 0.81855 |
| Steeper curve | 2.00 | 70% | 1.35 | **0.82297** |
| Higher cap | 2.00 | 86% | 1.35 | 0.81590 |
| Highest cap and exponent | 2.00 | 90% | 1.50 | 0.80892 |
| Shorter | 1.55 | 70% | 1.18 | 0.81560 |
| Longer | 2.60 | 70% | 1.18 | 0.81156 |

Only the steeper 70% curve improved the mean. It improved each of the four strips.

The score is 1 minus the average binary log loss in bits on the encoded data before error correction. Higher is better. A score of 0.82 does **not** mean 82% correct. Each recipe used two strips on each of layers 0 and 2. These share the original format's source seeds. We selected the highest mean among the five alternatives for a new comparison on layers 1 and 3 with fresh seeds.

## Packet check

**Both recipes recovered 0 of 36 packets in the short test.** The steeper curve left fewer wrong bits in all four strips. It still missed about 208 bits per packet on average. I would keep the 2 ns timing and test this small shade adjustment at a less crowded spacing before adopting it.

| Recipe | Bit score | Payload errors / 196,416 bits | Residual error rate | Exact packets |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.82647 | 7,975 | 4.060% | 0 / 36 |
| Steeper curve | 0.82674 | 7,502 | 3.819% | 0 / 36 |

That is a 5.9% relative drop in the error count. The initial bit score improved in only two of four strips on fresh data. These are paired observations on two coating models, too small a sample to claim a repeatable gain across discs.

Each recipe faced the same data, write error draws and underlying offsets within a comparison. The simulated photon counts can differ when the light changes. Five known pilot strips calibrate the [21-row reader](../robust_next/spatial.py). It processes the middle 12 rows of a 24-row scene with 1,596 positions per row. We retain two read positions at ±25 nm with a common offset of up to ±10 nm per data strip, averaging 32 passes per position at 1/32 read speed. Random write errors have standard deviations of 1.25% in power, 12.5 ps in duration and 3.75 nm in each position coordinate. Average power drifts by +1% then +2% across the two data strips after calibration. This compresses a full group's drift into the short sample.

The [packet decoder](../parityboost_next/decoder.py) uses a single 32-round setting with a likelihood weight of 0.9. The reader knows the addresses. Only the evaluator sees original bytes for scoring. The mask in [check.csv](check.csv) records accepted packets, each compared byte for byte. Residual errors count wrong payload bits in the final hard decisions, including rejected packets. Group repair and alternate decoding settings were omitted. With only 18 packets on each of two layers, this does not establish a density, a whole-file success rate or a hardware tolerance.

The 475.20668304 GB projection assumes 54,436 complete regions per layer, 18 groups per region, 177 user packets per group and user payload sizes of 688, 676, 688 and 688 bytes across the four layers. It is a geometry calculation using the same overhead as the original format.

## Reproduce

From the project root, run `python3 -B drive_next/audit.py` to recount the CSV results and geometry with the standard library. It checks the rows, settings, seeds, recipe selection, totals and summary. It cannot recheck individual bytes without rerunning the simulation.

To regenerate [screen.csv](screen.csv), [check.csv](check.csv) and [summary.csv](summary.csv), use the [project dependencies](../shape-requirements.txt) and run the following in order.

```sh
python3 -B drive_next/tune.py screen
python3 -B drive_next/confirm.py
python3 -B drive_next/audit.py write
```

The simulations use two worker processes. Local thermal tables are created in `drive_next/scratch` when needed. The standard 2 ns tables can also be read from the earlier project cache. The [screen](tune.py) and [confirmation](confirm.py) regenerate optical observations and do not store them.

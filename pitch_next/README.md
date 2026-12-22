# How tightly can we pack marks along the track?

**At 153 nm, a short simulation recovered all 108 packets, representing 67,500 original bytes.** That spacing would fit 405.24 GB using whole strips, or 401.18 GB with a 1% reserve. At 124 nm the same layout would geometrically fit 500.05 GB. The simulated reader recovered **zero of 108 packets** at that spacing in 64 passes. These are short tests of particular settings on the [400 GB layout](../capacity_next/README.md).

Picture writing in the same notebook with the same pen but moving the letters closer together. The ink in neighbouring letters starts to overlap. Looking several times helps with noise in each photograph. If the ink itself spread in the wrong place, every photograph still shows the same misplaced ink.

## Results from four simulated layers

Each line tests 108 file packets, 27 per layer. All packet counts require the original bytes to match. The first read budget is 64 passes per row. In the final column the reader can request up to three further sets of 64 passes on each strip where a packet was missing. A dash means this retry was not tested. No repairs across packets were used in these counts.

| Spacing | Whole strips, GB | With 1% reserve, GB | Initial coded-bit errors | Packets at 64 passes | After selective rereads |
|---:|---:|---:|---:|---:|---:|
| 155 nm | 400.00 | 396.00 | 4.85% | 108 | — |
| 154 nm | 402.60 | 398.57 | — | 108 | 108 |
| 153 nm | 405.24 | 401.18 | — | 108 | 108 |
| 152 nm | 407.90 | 403.82 | — | 75 | 108 |
| 150 nm | 413.34 | 409.21 | 6.67% | 21 | 88 |
| 140 nm | 442.88 | 438.44 | 11.80% | 0 | — |
| 124 nm | 500.05 | 495.05 | 20.71% | 0 | — |

At **152 nm** a first set of scans delivered 75 of 108 packets. Repeating the scans only on strips with missing packets brought the total to 107 on the second set and 108 on the third. This spacing would fit 403.82 GB after a 1% reserve. The first 64 passes at 153 nm already returned all the data in this short sample.

Each coded-bit error percentage counts wrong signs in the reader's initial estimates of 660,960 coded bits, before error correction. Packet counts include software retries on those readings. There were no timing slips detected in the main sweep, no clipped commands and no accepted wrong packets. The finer spacing study saved packet decisions only. A remaining gap means the optical decoder alone could not read all the sample packets at that budget. Whether full groups could absorb those losses is untested here.

[All counts and projected capacities](summary.csv) · [Main sweep](sweep.csv) · [Repeated observations](repeat.csv)

## What happens with less precise laser control?

We increased all three random write errors by a quarter. The standard deviation of peak power went from 1% to 1.25%, pulse duration from 10 to 12.5 picoseconds and position from 3 to 3.75 nm per axis. The same change applies to the calibration strips. Each mark has its own errors. A gradual or abrupt brightness change shared across many marks is a [different problem](../refresh_next/README.md).

| Spacing | Usual write errors, 64 passes | Larger errors, 64 passes | Larger errors, selective rereads |
|---:|---:|---:|---:|
| 155 nm | 108/108 | 42/108 | 105/108 |
| 150 nm | 21/108 | 0/108 | — |

On these same twelve strips, the 155 nm reader under larger errors recovered 88 packets by 128 passes and 101 by 192 passes. At 150 nm under the usual errors the corresponding counts were 66 and 80. The reader kept earlier successes. These small samples measure how many packets could be rescued on these specific marks.

## Why shrinking by 5 nm alone is insufficient

Each packet has room for 765 coded bytes. The four payloads of 632, 636, 616 and 616 average 625 bytes, plus 12 for length, checksum and local address. The remaining space protects the data inside a packet. With 150 nm spacing and whole strips, fitting 500 GB would need an average of about **756 user bytes per packet**. Even removing all the internal repair bytes leaves only 753 user bytes and 497.996 GB. This calculation keeps the calibration, track spacing, marker and group repair charges fixed.

## Scope and reproducibility

* Four coating simulations, IDs 140, 141, 152 and 255 in layer order, use the same [two-position optical model](../read_next/paired.py), 405 nm light, 160 nm between staggered rows, eight states, 2 ns pulses and 70% calibrated contrast target. The reader makes 32 passes 25 nm to one side of the row and 32 to the other. The pair has a common lateral shift drawn uniformly from −10 to +10 nm for each packet strip. The [decoder](../read_next/hybrid.py) uses nearby marks and can retry alignment and known header bits.
* For each spacing and control condition, we simulate two power probes and five training strips per layer. We write the first three strips of a 360-strip region. The reader is given only the known geometry, packet sizes, local addresses and training data. The source bytes are used for writing and scoring. Every condition shares the file, random seed of 4,780,000 plus layer model ID, underlying write-error draws, displacement draws and initial timing setup. Photon noise can differ when signal intensities change.
* The [extra-read test](repeat.py) reuses the [recorded optical pattern](../capacity_next/rescan.py), fixed lateral displacement and common timing disturbance. It averages aligned readings at 128, 192 and 256 passes if required. It keeps packets already recovered and stops on success. The five training strips remain at 64 passes. In the repeat table the digits in each miss column identify missing lanes from 0 to 8. A dash means all nine were recovered. The same 24 strips appear in both studies for the usual 150 nm and larger-error 155 nm conditions. We check for identical initial erasure patterns. These are paired comparisons, with no additional independent payloads from rereading.
* [Capacity arithmetic](audit.py) follows the [circular packing convention](../capacity_next/rings.py). Allow complete strips only, continue a set across bands, and count 18 groups with 177 user packets per group for every 367 strips. The rounded reserve deducts at least 1% of whole sets. The short tests do not exercise the group repair code or the full 360-strip interval between calibrations. A short match alone cannot establish long-term reliability or retail hardware behaviour.

Run the audit with the Python standard library. To regenerate the two simulations, use a separate copy with [the numerical dependencies](../shape-requirements.txt). The last three commands replace the saved measurements and summary.

```sh
python3 -B pitch_next/audit.py
python3 -B pitch_next/pitch_sweep.py
python3 -B pitch_next/repeat.py
python3 -B pitch_next/audit.py build
```

[Initial sweep code](pitch_sweep.py) · [Selective rereads](repeat.py) · [Audit and summary source](audit.py)

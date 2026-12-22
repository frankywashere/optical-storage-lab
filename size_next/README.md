# Giving the clearer layers more data

The first two simulated layers could carry larger packets than the other two. **A fresh check at 632, 636, 616 and 616 user bytes per packet recovered all 432 packets**, or 270,000 bytes. That layout would fit **385.51 GB** with the previous space allowance for calibration and repair. A 400 GB projection needs one calibration to last roughly three times as long. The short tests in this chapter do not establish that.

Each packet has space for 765 coded bytes. Twelve bytes carry its address, length and checksum. Increasing the user payload takes room from the error correction inside the packet. Think of writing a little extra on the clearer sheets of a notebook while leaving more room to correct mistakes on the others.

## What happens at equal packet sizes?

We kept the same [reader and writer model](../read_next/README.md) as in the [moving-offset trial](../read_next/validation.py). We tried each packet size on four representative responses, IDs 140, 141, 152 and 255 in layer order. Each cell counts exact packets from four strips, out of 36. For each layer the four widths use common seeds for the source, calibration and simulated disturbances. Different packet sizes change the recorded pattern.

| User bytes | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Total out of 144 |
|---|---:|---:|---:|---:|---:|
| 624 | 36 | 36 | 33 | 36 | 141 |
| 632 | 36 | 36 | 26 | 32 | 130 |
| 640 | 36 | 36 | 18 | 27 | 117 |
| 648 | 31 | 34 | 8 | 18 | 91 |

The first two layers passed through 640 bytes and lost packets at 648. Layer 2 had trouble even at 624. We kept the existing 616 bytes on both weaker layers. A 632-byte payload on layer 0 and a 636-byte payload on layer 1 leave some room below 640. Layer 1 had slightly better first-pass confidence in these tests. This was one design choice, with no search for the absolute maximum.

[All equal-size trials](screen.csv) · [Independent arithmetic and counts](summary.csv)

## Fresh check with different sizes by layer

We changed the random seeds and ran 12 strips per layer. There were 108 packets on each. The first pass recognized just 10 of 432 packets. The decoder used surrounding marks, estimated sideways shifts and known header bits to recover every packet on the same scans. The address, length, checksum and payload were verified. No packets with incorrect contents were accepted.

| Layer | User bytes | Correction bytes inside each packet | First pass | After retries |
|---|---:|---:|---:|---:|
| 0 | 632 | 121 | 1 | 108 |
| 1 | 636 | 117 | 9 | 108 |
| 2 | 616 | 137 | 0 | 108 |
| 3 | 616 | 137 | 0 | 108 |

The decoder was told the fixed packet size for each layer. It did not receive the actual movement or original data. This short simulation assumes 405 nm optics, 155 nm along the track, 160 nm between staggered rows, 14-site timing markers and eight shades on both rows. The target contrast is 70% of each row's calibrated range capped first at 0.16. The readout combines 32 scans on each side of the nominal row at offsets of −25 and +25 nm. Each data strip receives one additional simulated displacement drawn uniformly from −10 to +10 nm, shared across the two views. That displacement can change from strip to strip. The model does not represent fully variable tracking within a strip or long-term drift.

[New payloads and seeds](fresh.csv) · [Reader logic](../read_next/hybrid.py) · [Simulated displacement](../read_next/paired.py)

## What would it take to reach 400 GB?

The net projection depends on how often seven known strips are needed to recalibrate. These are area calculations. We did **not** record or recover 120, 240 or 360 strips per calibration in this chapter.

| Data and repair strips per calibration | Total strips including calibration | Mean user bytes needed for 400 GB | Projection at 625 mean bytes |
|---|---:|---:|---:|
| 120 | 127 | 648.49 | 385.51 GB |
| 240 | 247 | 630.62 | 396.43 GB |
| 360 | 367 | 624.66 | 400.22 GB |

One strip contains 12 rows of 1,596 sites. The projection counts whole calibration regions in the annulus from 24 to 58 mm radius on each layer. Each group of 120 strips reserves two for recovery and assigns nine user packets to each of the remaining 118. Increasing the distance between calibrations keeps those recovery costs fixed per group. We calculated each layer's capacity with its own payload, then summed the four. GB is decimal. The raw CSV column named projected assumes 120 strips and four identical layers, so average its four values for a mixed-width estimate.

The 400.22 GB scenario leaves only 0.22 GB above the target before filesystem space, spares or defects. The short test transmitted no complete outer repair groups. It cannot establish reliability at any of the three projected capacities on a commercial disc.

## Reproduce the comparison

The [audit](audit.py) checks the recorded conditions, seeds, exact counts, failures and capacity arithmetic. It uses the Python standard library. To regenerate the optical tests with two worker processes, use Python 3.12 with the [numerical requirements](../shape-requirements.txt) in a separate copy. The [test script](size.py) reuses the prior reader code and overwrites the two input tables.

```sh
cd size_next
python3 -B audit.py
python3 -B size.py screen
python3 -B size.py fresh
python3 -B audit.py
```

[Summary](summary.csv) · [Verification](verification.txt)

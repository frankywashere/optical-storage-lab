# Can a damaged packet still help us read a denser Blu-ray?

**475.21 GB at original precision and 448.42 GB with 25% more random write error** are the highest densities in this round with complete file recovery. I would keep 468.27 GB and 437.02 GB as comparison layouts. Those two recovered every packet on the first attempt at the corresponding precision. None of the results is a full-disc reliability estimate.

The 128 GB blank, four recording layers, eight brightness levels, 405 nm light and 0.85 numerical aperture all stay in the model. We changed the software and allowed much slower reading. **No physical disc was tested.** Each capacity describes how much file data would fit if a small layout repeated successfully across all four layers.

[All packet screens](results/comparison.csv) · [All repair groups](results/groups.csv) · [Replay from optical observations](results/higher/replay.txt) · [Audit](results/verification.txt)

## The most useful idea

Imagine trying to read nine damaged pages. A smudge hides a different word on each one. If you throw away each page with a smudge, you need nine replacements. If you keep what you can still read, a few clues may fill in the gaps.

The earlier group repair treated each rejected packet as completely missing. We still require that check, but we can use the rejected reading as a source of clues. Each bit comes with an estimate of how likely it is to be right. Three repair packets give us 24 yes-or-no constraints at every byte position. The reader looks for changes to the most doubtful bits that would satisfy those constraints. It passes those suggestions back to the packet decoder. A fresh check decides whether to accept each new packet.

In one of the 448.42 GB groups, the ordinary reader rejected **20 packets**. Trying a shorter decoding cycle recovered two. The new clues helped the decoder recover the other 18. Every accepted packet matched the original data. If the laser had missed those packets entirely, three repair packets could only guarantee replacement of three. This method depends on the surviving information in a partial reading.

[The hardest 448 GB group](results/step/log3.csv) · [Remaining gaps after each attempt](results/step/clues3.txt) · [Soft repair code](clues.py) · [Checks with and without evidence](test_clues.py)

## Complete groups

Each row includes 20 strips of nine packets on each layer. The last three packets of each group contain repair data. We checked the 177 original payloads per layer against the source. The third column counts packets the inner decoder accepted before group repair, including its calibration retries. Numbers in the last column count only the original file. All cases had a gradual 2% increase in average write power after calibration, plus a common read offset of up to 10 nm on each strip. A higher scatter setting increases each random writing error by one quarter.

| Projected GB | Random write error | Accepted before group repair | File result |
|---:|---|---:|---|
| 437.02 | Higher | 720 / 720 | 461,616 bytes matched |
| 442.39 | Higher | 708 / 720 | 467,280 bytes matched after nine soft recoveries and three ordinary repairs |
| 448.42 | Higher | 685 / 720 | 473,652 bytes matched after 35 recoveries from rejected readings |
| 455.79 | Higher | 432 / 720 | Failed. Only 445 accepted after retries. All four groups remained incomplete |
| 462.03 | Original | 720 / 720 | 471,528 bytes matched |
| 468.27 | Original | 720 / 720 | 477,900 bytes matched |
| 475.21 | Original | 660 / 720 | 484,980 bytes matched after recovering all 60 rejected packets |

The [442.39 GB replay](replay.py) began in an input directory containing only the four simulated optical records and their public calibration patterns. We used two views of each row at opposite offsets, already aligned and averaged across 32 passes per offset. The replay independently decoded each strip, reconstructed missing packets and matched all 467,280 original bytes in a separate comparison. Separate optical replays also checked the [448.42 GB sample](results/step/replay.txt) and [475.21 GB sample](results/edge/replay.txt). The supplied source data is for scoring. The [stored decisions](records.py) allow a faster independent check of group repair.

A regional test this size covers **one group per layer**, one eighteenth of a full calibration region. It deliberately puts all nine packets of a strip in the same group so that we can test real repairs in a small sample. Losing an entire strip would exceed that group's three-packet allowance. The [earlier 427.60 GB test](../aperture_next/README.md) spread losses among groups and recovered 7,965,000 bytes over 72 groups. That is still the longer test.

The 455.79 GB file was a harder test than the earlier four-strip screens. All 720 packets faced increased scatter with a 2% ramp, new data, a different distribution of repair packets and a single initial calibration setting. There were still 88, 140, 30 and 17 gaps on the four layers after all retries. We cannot attribute that loss to any single change.

The 475.21 GB layout is about 24.79 GB short of the 500 GB target. Holding back 1% of complete regions would lower it to 470.45 GB. The corresponding 448.42 GB estimate becomes 443.94 GB. The 468.27 GB and 475.21 GB samples used different seeds and packet sizes. Those results suggest a narrow margin. They do not measure how often future groups would fail.

## What changed the result at 455.79 GB?

We returned to the short test that went from 144 accepted packets to 27 when the laser became less precise. The new reader sees 21 rows at a time. It learns how much of a mark's apparent brightness comes from neighbouring marks. Then it estimates how trustworthy each reading is, taking the neighbours' brightness into account. The error-correcting code and the brightness estimator exchange information over several rounds.

| Test on the original file with higher write errors | Correct packets out of 144 |
|---|---:|
| [Previous reader](../aperture_next/results/strongest.csv), quarter speed | 27 |
| [Adjusting write power to nearby marks](../prebias_next/README.md), best alternative | 21 |
| [Longer exposures](../dwell_next/README.md), original reader at 1/32 speed | 56 |
| [Better noise estimates and error correction](../parityboost_next/README.md), quarter speed | 57 |
| [Combined 21-row reader](results/combined.csv), quarter speed | 77 |
| Same combined reader at 1/32 speed | 112 |
| [Randomly permute all nine packets](results/spread.csv), 1/32 speed | 107 |
| [Cycle ownership by row and column](spread.py), 1/32 speed | 118 |
| Rotate ownership in pairs of rows, 1/32 speed | 96 |
| Refit shade centres, original positions, 1/32 speed | 115 |

Changing placement requires writing a new pattern. At the same placement, changing read speed varies the optical observations but keeps the modeled marks fixed. These are competing tests. Their gains overlap. None of these short runs includes a full repair group. We selected settings using these samples.

The [next short tests](results/border.csv) added drift. At 1/16 speed the reader recovered 143/144 near 441 GB with higher error and 141/144 near 466 GB with original error. [Transferring protection to the first two layers](results/rebalance.csv) left only 78/144 in another higher-error 455.79 GB sample. That trial also changed the data, noise draws and drift. At 500.18 GB, even at original precision with no extra drift, the 143 nm layout recovered only **10/144**. The earlier two layouts near 500 GB recovered zero. We have no evidence of recovery at that density.

## Conditions and tradeoffs

* The write model assumes 2 ns pulses, seven written shades plus blank, and staggered marks on both grooves and lands at 160 nm radial intervals. Original scatter is 1% in peak power, 10 ps in pulse duration and 3 nm on each placement axis. Higher scatter is 1.25%, 12.5 ps and 3.75 nm respectively. No current physical capability is implied.
* The [filter screen](results/taps.csv) tried 11, 13, 17 and 21 rows and three regularization settings on layers 0 and 2. A larger bit-confidence score means the decoded probabilities agreed better with the original bits. The 21-row filter with regularization 0.0001 won on both. The answer bits were used to score and choose settings. Only public pilots train each layer's filter. The [implementation check](test_clues.py) compares the new implementation with the old one at identical 11-row settings.
* [The combined decoder](combined.py) first estimates the brightness scale and offset separately for the two row types. It can retry with the original reference. The [group reader](groups.py) also refines the eight centres by clustering the measured values with a bias toward calibration. This assumes reasonably balanced shades. The 21-row linear fit has 1,338 input samples across two views. Its output goes through a nonlinear correction and a predictor with up to 56 neighbouring positions. The simulator renders 24 rows and scores the middle 12. Outer filter taps can wrap across the 24-row boundaries. Part of the nonlinear filter wraps within the central 12. A physical spiral has different edges.
* All complete-group tests use 64 passes per row at 1/32 of the original model speed. This gives eight times the exposure per pass of the earlier quarter-speed test. Even counting only data travel by one spot, a full scan would take roughly **1,323 days**, or 3.6 years. Extra seeks, guard rows, calibration and decoding time would add to that. More light might also change the material.
* Calibration is charged as two power probes and five known strips per 360 data strips. The short groups compress a full 2% power ramp into 20 strips. They do not test whether a calibration remains useful over 360 strips. Each strip spans 1,596 sites by 12 rows. Counting whole strips in circular bands from 24 to 58 mm gives 52,596 complete sets at 148 nm spacing and 54,436 at 143 nm. Multiply the set count by 18 groups, 177 data packets and the sum of the four payload sizes. Divide by a billion for decimal GB. The tables include a separate 1% spare-space example. Physical addressing across the entire disc, tracking overhead and a filesystem would cost additional space.
* The optical and thermal responses are assumed. Layer IDs 140, 141, 152 and 255 are simulated coating responses. The model treats each layer separately and omits scratches, cross-layer echoes, damage from repeated reading and aging. Whether real BDXL media and an affordable pickup can produce and distinguish enough shades in both locations remains unanswered.

## How to reproduce the results

Run the following from the project root using Python 3.12 and the [simulation packages](../shape-requirements.txt). The first two commands audit existing records and run sanity checks. The replay uses a temporary input directory. It copies only the four optical recordings, which include the public pilot labels. The original files enter the separate comparison after decoding.

```sh
python3 -B robust_next/audit.py
python3 -B robust_next/test_clues.py
work=$(mktemp -d)
mkdir "$work/signals"
cp robust_next/results/higher/optical*.npz "$work/signals/"
python3 -B robust_next/replay.py higher "$work/signals" "$work/out.bin" 4
cat robust_next/results/higher/file*.bin | cmp - "$work/out.bin"
```

To regenerate the tables, use a separate copy of the project. The following commands replace experiment results. The last argument of the short studies sets the number of parallel workers. The larger jobs can use considerable RAM. Four workers suffice. Compiled caches and temporary training data are excluded from the archive.

```sh
python3 -B robust_next/scenes.py
python3 -B robust_next/spatial.py 4
python3 -B robust_next/combined.py 4
python3 -B robust_next/spread.py 4
python3 -B robust_next/border.py 4
python3 -B robust_next/rebalance.py 4
python3 -B robust_next/groups.py 4 higher normal reserve step push
python3 -B robust_next/recover_groups.py 4 higher normal reserve step push
python3 -B robust_next/last_pair.py 4
python3 -B robust_next/audit.py build
```

The configuration names identify the saved directories. The higher-error tests are reserve (437.02 GB), higher (442.39), step (448.42) and original (455.79). The original-precision tests are normal (462.03), push (468.27) and edge (475.21). We tried up to five optical calibration settings on the first three runs, two on step and push, and one on original and edge before the group decoder. The base seeds are 9,710,000 for higher and normal, 10,120,000 for reserve, 10,710,000 for step and push, and 11,130,000 for original and edge. We add the coating ID to each base seed. We chose the two densest configurations after the first group tests. These are exploratory experiments.

The group algorithm first retries unaccepted packets with 12 iterations to collect estimated bit confidence. In each byte column, the three equations over bytes become 24 binary equations. The decoder selects independent columns among the least reliable bits by elimination. It tries changing zero, one or two of the 12 least certain remaining bits. The lowest weighted disagreement sets a proposed sign for each bit. At most three retries add weights 4, 7 and 11 to these signs in the inner packet decoder. A packet has to pass its error-correction checks, length, address and CRC. Once at most three packets are missing, ordinary erasure correction finishes the group. The method can still choose incorrect bits. The tests compare every accepted packet and every successful final file to the transmitted bytes.

[Source of all group settings](groups.py) · [Original channel](../aperture_next/band.py) · [Confidence decoder](../parityboost_next/decoder.py) · [Audit code](audit.py)

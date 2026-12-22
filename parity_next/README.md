# Sharing repair space across groups

**A different arrangement of the same 18 repair packets can save a concentrated failure.** Consider the earlier 379.96 GB attempt in [room.csv](../read_next/results/room.csv). On layer 1 the last three lanes each lost three packets. Every other lane was clean. Three groups ran out of their two repair packets while six groups needed none. Redistributing those packets into six larger groups can recover all the data for that loss pattern, regardless of which strips failed.

The [subsequent fainter writing method](../read_next/README.md) had already solved this particular problem. Rearranging repair packets gives another way to handle uneven losses. We tested the coding in software. Changing the recorded repair bytes could also change the optical errors. No optical signals were generated in this study.

## What was tested

We sent fresh random bytes through the project's [Cauchy erasure code](../slow_outer.py), removed specified packets including any missing repair packets and compared every reconstructed byte with the source. A rejected packet has a known location. The code assumes retained packets are correct. A successful group must match its source in full. The fixed-rate comparisons keep each physical user packet in the same place. They change which repair packets protect it.

### Exact missing positions

[The replay table](archive.csv) applies three layouts to 24 archived lists of missing packet positions. These come from the [joint reader](../joint_next/protected.csv), [contiguous arrangement](../density_next/results/blocks.csv), [interleaved arrangement](../density_next/results/woven.csv) and [170 nm trial](../density_next/results/hard170.csv). Each row uses the packet length from its original test. The reconstructed bytes are newly generated for these tests.

* In the contiguous test, response 255 lost eight packets. The old grouping restored 7 of 9 groups. The new skewed grouping restored **6 of 6** with the same number of repair packets. That recovered all 632,952 user bytes for this example.
* In the same test, 23 losses on response 152 were beyond the 18-packet budget. Neither layout recovered everything.
* The earlier joint-reader comparison had 9, 0, 256 and 90 first-pass losses across the four layers. Both arrangements recovered the first two regions. Neither could recover the last two. The actual joint decoder recovered every packet before group repair, leaving no losses in its own four masks.

### When only lane totals were saved

In [the read experiments](../read_next/results/proof.csv) and [adaptive trials](../adaptive_next/results/limit.csv), the CSVs give losses per lane. They omit the strip numbers. We therefore calculated [bounds](bounds.csv). Pass means every placement of those losses fits. Fail means none can fit. Unknown means both are possible. Layers 2 and 3 in the room and faint rows are reused from proof. These entries do not add independent evidence.

For the skewed grouping, lanes 0, 5 and 7 share a pair of groups. Lanes 1, 3 and 8 share another pair. Lanes 2, 4 and 6 form the third. Each group can replace three lost packets. Each lane sends even strips to one group and odd strips to the other. Totals up to three in one pair always fit. More than six always fail. At four to six losses, the split matters.

The three damaged lanes 6, 7 and 8 in the room trial now each have a separate pair. We tested [all 64 even/odd count combinations](partitions.csv) for both six-group layouts, using explicit synthetic positions for each split. All 128 runs recovered 654,192 user bytes each. This spans all possible group loads for those lane totals. The code corrects any three known erasures within a group. We have no record of the original even/odd split.

The 143 losses in the earlier 386.13 GB attempt and the 45 and 20 losses on the difficult adaptive layers still exceed 18 in their respective regions. All four stress rows in the adaptive trial fit both six-group arrangements even under the least favourable distribution.

## How to place the packets

Number regions r, lanes i and strips j starting from zero. Each region holds 120 strips with nine packet positions per strip. Each code group stores its user packets first, then its repair packets. The mapping is reversible by enumerating all physical positions once. The last two strips in each region remain repair packets in every full-rate protection scheme below.

| Scheme | Groups × length | Repairs per group | Group number | Position within group |
|---|---:|---:|---|---|
| Original lanes | 9 × 120 | 2 | i | j |
| Fold | 6 × 180 | 3 | i mod 3 + 3 × ((j + k) mod 2) | 3 × floor(j / 2) + k |
| Skew | 6 × 180 | 3 | (i + k) mod 3 + 3 × ((j + k) mod 2) | 3 × floor(j / 2) + k |
| Pair | 9 × 240 | 4 | (i + 3r) mod 9 | 2j + r |
| Triple | 18 × 180 | 3 | 2 × ((i + 3r) mod 9) + j mod 2 | 3 × floor(j / 2) + r |

Here k = floor(i / 3). The first three schemes apply separately within each region. The pair scheme covers two regions together, the triple scheme three. The triple design uses 180-packet groups because the current implementation accepts at most 256 packets per group.

## What could break

[Constructed controls](controls.csv) test both favourable and adverse patterns. None represent additional optical observations.

* Lose two even-strip packets from lane 0 and two odd-strip packets from lane 5. Original lanes recover both sets. The skew layout sends all four losses to one group and fails.
* Repeat the room pattern in two consecutive regions. Rotating lanes by three between regions allows four checks per 240 packets to recover all 1,308,384 user bytes. Pooling the same lanes without rotation fails. If the second region's damaged lanes move from 6–8 to 3–5, the rotating scheme fails and the unrotated one succeeds.
* Dropping from four repair packets to three per 240 still repairs the repeated three-lane example. It loses a four-packet burst in one lane that the four-check version survives. It also fails when two complete strips disappear in each of the two regions.
* Three repetitions in the three-region arrangement recovered all 1,962,576 bytes in this constructed case.

## Does it make room for more data?

[Capacity arithmetic](geometry.csv) uses 616 user bytes per packet, 14-site timing marks, 155 nm along the row and 160 nm between staggered rows on four layers. All figures are conditional. The calibration reuse cases require stability over longer regions.

| Layout | Calibrate every 120 strips | One calibration across the whole span |
|---|---:|---:|
| One region, original or skew | 379.96 GB | 379.96 GB |
| Two regions, four checks per 240 | 379.96 GB | 390.73 GB |
| Two regions, three checks per 240 | 381.57 GB | 392.38 GB |
| Three regions, three checks per 180 | 379.95 GB | 394.45 GB |

Most of the extra space in the right column comes from sharing seven calibration strips over a longer distance. Cutting nine repair packets from a pair of regions buys just 1.66 GB at that calibration frequency. Keep four checks per 240 for initial testing. Pooling increases the amount of data needed to repair a missing packet. The model excludes filesystem and spare capacity.

## Reproduce

Use Python 3.12 with [the numerical requirements](../shape-requirements.txt) for regeneration. The [audit](audit.py) uses the standard library and saved results. The [simulation](distribute.py) overwrites the five CSVs in this folder when rerun.

```sh
python3 -B parity_next/distribute.py
python3 -B parity_next/audit.py
```

# One calibration for three times as much data

**The layout projects to 400.22 GB. We recovered all 7,965,000 original bytes in the simulated sample after revisiting one strip.** The four layers used the same 128 GB BDXL model and the same 405 nm optics as the 379.96 GB experiment. We gained 20.26 GB in the area estimate. The sample is one of 50,247 ideal sets, about 0.002% of that projection. Only the 128 GB factory rating is established on hardware.

[See the successful repair](results/repair.txt) · [Check the original failure](results/verification.txt) · [Replay the sample](region_replay.py)

Imagine a printer that puts a colour chart at the top of each page. If the ink stays consistent, we could print the chart once every three pages and use the freed space for the file. We also let the clearer layers carry a little more text on each line. The chart analogy has a catch. Any change in the printing process can leave the reader using an outdated guide to the shades.

## What paid for the extra space?

Each set starts with two strips for adjusting the write power and five known patterns for training the reader. Nine packets share each subsequent strip. Decimal GB are used throughout.

| Recorded strips per calibration | Payload per packet, layers 0 to 3 | Projected GB |
|---:|---|---:|
| 120 | 616 on all four | 379.96 |
| 120 | 632, 636, 616, 616 | 385.51 |
| 240 | 632, 636, 616, 616 | 396.43 |
| 360 | 616 on all four | 394.45 |
| 360 | 632, 636, 616, 616 | **400.22** |

The first row comes from [the earlier long trial](../read_next/README.md). The last row is the layout tested here. The middle rows illustrate the geometry. We first [tested payload size separately](../size_next/README.md). In a fresh short trial the four selected payloads recovered 432/432 packets. We then froze those choices and changed the random seeds for the long test.

## What the long simulation actually read

One set on each of four modeled layers contains 1,440 strips of packets, plus 28 calibration strips. The decoder initially accepted 722 packets. After using the neighbouring marks and retrying alignment and header constraints it had 12,931 of 12,960. No accepted packet differed from the transmitted one.

| Layer | User bytes per packet | Packets recovered before group repair | Most losses in one group | Good groups after repair |
|---:|---:|---:|---:|---:|
| 0 | 632 | 3,216 / 3,240 | 4 | **17 / 18** |
| 1 | 636 | 3,240 / 3,240 | 0 | 18 / 18 |
| 2 | 616 | 3,239 / 3,240 | 1 | 18 / 18 |
| 3 | 616 | 3,236 / 3,240 | 1 | 18 / 18 |

The first full attempt therefore **failed**. We verified 7,853,136 of 7,965,000 user bytes in complete groups. Group 7 on layer 0 lost four packets at strip indices 293, 325, 337 and 353. Three repair packets were available. One more recovered packet would be enough.

**A targeted second reading fixed the shortfall.** We [reran the entire affected layer](rebuild.py) and saved every packet the receiver accepted. We got [the same 3,216 packets and 24 gaps](results/rebuild.txt). The [repair program](repair.py) identifies the earliest missing strip in any overloaded group from the gaps alone. Here it chose strip 293. Averaging 64 extra passes with the original 64 recovered all three missing packets on this strip. The group code then recovered the remaining 21 missing packets on layer 0. [All 2,013,552 user bytes matched](results/repair.txt). Combined with the other three layers from the original run, this gives **72 of 72 groups**. Feeding the reader a duplicate of the first observation instead left the same group incomplete.

This replay uses saved packet decisions for the rest of layer 0, including explicit gaps. It decodes the disputed strip from optical signals and runs the group code on the actual surviving bytes. It excludes the source file until scoring. The policy was developed after observing this failure. Its success here needs testing on other seeds.

We used one coating response per layer throughout this run. Each strip had a fresh simulated lateral displacement between −10 and +10 nm. Both sets of scans saw that same displacement, recorded marks and underlying timing disturbance. We took 32 passes at each of two positions, 25 nm to either side of the centre line. Five known optical patterns trained the decoder once. The common 70% target refers to the calibrated optical contrast range. It does not specify the laser's electrical power.

The receiver used [neighbouring marks](../joint_next/experiment.py), [sideways realignment](../read_next/recenter.py) and [known local address and length](../read_next/header.py). It had no copy of the unknown payload. The scoring code compared accepted packets with the original bytes. Group repair used only the receiver's output and the recorded redundancy.

[Layer 0](results/2820140.csv) · [Layer 1](results/2820141.csv) · [Layer 2](results/2820152.csv) · [Layer 3](results/2820255.csv) · [Independent recount](results/verification.txt)

### Where the repairs go

A packet occupies 2,040 three-bit positions or 765 coded bytes. Twelve bytes hold its length, checksum and local address. The four payload sizes leave 121, 117, 137 and 137 bytes for correction inside each packet. To repair whole missing packets, each layer has 18 separate groups of 180 packets. Each group holds 177 user packets and three repair packets. This spends the same fraction on group protection as the previous two in 120. A fourth missing packet in the same group exceeds the allowance. This protection assumes the other packets are correct.

We send the nine packets on one strip to nine different groups. The next strip uses the other nine groups. Every 120 strips we rotate the assignment by three lanes. For strip j and lane l, both starting at zero, the group is twice ((l + 3 × floor(j / 120)) modulo 9) plus the parity of j. The position inside that group is floor(j / 2). In this layout the last six strips carry the repair packets. A [separate comparison](../parity_next/README.md) explores other placements and shows where they can fail.

### Does reading a second time help?

We also tested a more thorough strategy on every strip with a miss. Reinterpreting the original scan at nearby lateral positions recovered **2 of the 29** missing packets. Averaging one extra set of 64 passes instead recovered **20 of 29**. At up to three extra sets it recovered **26 of 29**. Three packets on strip 325 still failed after 256 passes. They belonged to three separate groups, each with three repair slots. The 13 affected strips took 19 extra sets of scans, about 1.32% extra data-strip passes, excluding seek and calibration time. This is a follow-up to the primary repair, using the original misses as its starting point.

The difference matters if another part of the recording is unreadable. We [counted the available repairs](results/dropout.csv) after imposing an additional loss of consecutive numbered strips on one layer at every possible start. With only the minimal retry, an additional lost strip would fit the budget in 1,086 of 1,440 cases. With the thorough strategy, **every tested run of up to four consecutive strips** would fit. Five fit at 1,249 of 1,424 starts. This [calculation](dropout.py) holds the other erasures fixed and excludes training strips. It assesses the packet code alone. It does not model the shape of a scratch or its effects on tracking.

For these extra reads we regenerated each affected strip from its original seed and required the original two-view readings to match the saved arrays exactly. We kept the same written pattern, common timing disturbance, optical positions and lateral displacement. Only the simulated per-pass disturbances changed. The reader averaged aligned scans and kept packets passing the original checks. It stopped on success or after three extra sets of scans. The nearby-offset trial instead interpolated the original signal at up to six additional shifts, 1, 2 or 4 nm either side of the estimated centre. These two trials were independent until the final union of accepted packets.

In [the retry table](results/rereads.csv) digits identify missing lanes from 0 through 8 and a dash indicates none. The average columns keep earlier recoveries. No further rereads were made after success. The sample deliberately contains all strips with missing packets, so it cannot estimate a general read failure rate.

## What the projection allows

The same modeled 405 nm, 0.85 numerical aperture pickup writes eight states including blank, with a 2 ns pulse for nonblank marks. The staggered rows cover both the groove and the land, with a 160 nm row interval and 155 nm spacing along the track. Nominal write scatter is 3 nm per axis, 1% peak power and 10 ps duration. We kept the earlier convention of charging each calibration strip one strip footprint.

```text
Area per layer in nm² = π × (58² − 24²) × 10¹²
Area per set in nm² = 155 × 160 × 12 × 1,596 × 367
Complete sets per layer = 50,247
User bytes in one set across all layers = 18 × 177 × (632 + 636 + 616 + 616)
                                      = 7,965,000
Projected file bytes = 50,247 × 7,965,000 = 400,217,355,000
```

That leaves **217.355 MB** over 400 GB. Dropping 27 complete sets across all layers leaves 400.0023 GB. Dropping 28 leaves 399.994335 GB. A 1% reserve rounded up to whole sets brings it to **396.21 GB**. We have yet to budget for a whole-disc index, a filesystem, long-range synchronization or actual defects.

### What if the strips must fit around a circle?

Dividing areas ignores the little scraps of space at the end of a turn. A [second calculation](rings.py) approximates the spiral as concentric bands of 12 rows each. A band is 1.92 µm wide and a strip runs for 247.38 µm. Between the assumed radii there are 17,708 whole bands. We round each inner circumference down to a whole number of strips. A set can continue on the next band unless stated otherwise.

| Packing assumption | Sets per layer | Projected GB |
|---|---:|---:|
| Area alone | 50,247 | 400.217355 |
| Whole strips in each band | 50,220 | **400.002300** |
| One further strip unused per band | 50,172 | 399.619980 |
| Whole strips and a 1% reserve | 49,717 | **395.995905** |
| Each set must fit entirely inside one band | 40,599 | 323.371035 |

The first circular estimate leaves **2.3 MB above 400 GB**. It requires the reader to keep calibration and addressing across band boundaries. The last row shows the cost of forbidding that. These are alternative geometric assumptions. A physical spiral, the drive's tracking system and the way a format handles seams will determine what is actually usable. [All 24 packing cases](results/rings.csv)

### How fragile is a shared calibration?

In a [separate short test](../refresh_next/README.md) at this spacing and these packet sizes, the unchanging reader recovered all 180 packets at steady power. When simulated write power rose gradually by 3%, recovery fell to 44/180. An abrupt 2% increase brought it to 0/180. Learning the shades again from checked packets, with a brightness adjustment if needed, yielded **180/180 in each condition**. This used five fresh strips per layer at addresses 120 through 124. Earlier strips were skipped. The longer 360-strip run had stable nominal power with per-mark variation. We have yet to combine sustained drift with that whole test. Repetitive data may also bias the brightness adjustment.

No commercial drive or disc was tested. This simulator uses periodic patches, a stable response within each layer and calibrated power curves. Real layer reflections, scratches, material ageing, heat history between distant patches and full-spiral tracking could change the result. We still need evidence that the commercial coating supports eight repeatable levels on both kinds of row and that a drive can expose the required write and raw read controls. [Drive limitations](../BDXL_PICKUP.md) · [Coating models](../BDXL_CALIBRATION.md)

## Reproduce or inspect the work

The saved prefix includes the first three strips from every layer, five public pilots per layer and the extra observations for the one missed strip. Its 108 file packets total **67,500 bytes**. The reader receives aligned observations and a known local format. It reads no reference bytes in decode mode. The check also tests that blank observations fail. This replay covers a small portion of the full run. [Read the replay log](results/replay.txt)

From the project root, use Python 3.12 and the [existing dependencies](../shape-requirements.txt). The first command needs only the standard library.

```sh
python3 -B capacity_next/audit.py
python3 -B capacity_next/dropout.py check
python3 -B capacity_next/rings.py check
python3 -B capacity_next/repair.py check
python3 -B capacity_next/repair.py decode capacity_next/results/record restored-layer.bin
python3 -B capacity_next/region_replay.py check
python3 -B capacity_next/region_replay.py decode capacity_next/results/record recovered.bin
```

To regenerate everything, use a fresh extracted copy with an empty scratch directory. The thermal tables are rebuilt as needed. The worker counts are adjustable. The simulations save intermediate observations under scratch, which is excluded from the archive.

```sh
python3 -B capacity_next/pooling.py candidate 4
python3 -B capacity_next/rescan.py 2
python3 -B capacity_next/region_replay.py record
python3 -B capacity_next/rebuild.py 6
python3 -B capacity_next/repair.py record
python3 -B capacity_next/repair.py check
python3 -B capacity_next/dropout.py
python3 -B capacity_next/rings.py
python3 -B capacity_next/region_replay.py check
python3 -B capacity_next/audit.py
```

[Long simulation](pooling.py) · [Extra reads](rescan.py) · [Nearby offsets](fine.py) · [Replay](region_replay.py) · [Audit](audit.py)

# Reading each row from two positions

**One retail-sized four-layer blank, a 405 nm Blu-ray optical model and a projected 379.96 GB.** This layout keeps eight brightness states and two rows per turn of the spiral. It gains 23.44 GB over [the 356.52 GB split format](../adaptive_next/README.md), or about 6.6%. The evidence is simulated file recovery on small strips. A retail disc or drive could behave very differently.

Picture two slightly blurry photographs of the same line of handwriting. One favours the ink just above the line and the other favours the ink just below it. Looking at the pair helps the software separate adjacent strokes. Here the pickup follows the same written row twice, slightly closer to the centre of the disc on one set of passes and farther out on the other. Both readings contain light from many marks.

[Results table](results/summary.csv) · [Verification](results/verification.txt) · [Saved recording test](results/replay.txt) · [How the earlier format works](../ROADMAP.md)

## What changed in the layout

| Feature | Earlier split format | Current candidate |
|---|---|---|
| Laser and medium model | 405 nm, four BDXL recording layers | Same |
| Rows and shades | Groove and land, 160 nm apart, eight states | Same |
| Along each row | 155 nm on layers 0–1, 160 nm on 2–3 | 155 nm on all four |
| Pulse duration | 2 ns | 2 ns |
| Maximum target contrast | Original capped calibration | 70% of that target on all four layers |
| Timing pattern | 20 positions | 14 positions |
| File data per packet | 596 bytes | 616 bytes |
| Within-packet correction | 157 bytes | 137 bytes |
| Optical read passes per data row | 32 centred | 32 at −25 nm and 32 at +25 nm |
| First long run, original user bytes restored | 2,531,808 | 2,616,768 |

The writer measures the brightness response of the two row types separately. The 70% rule compresses the range of target brightness changes. The corresponding change in laser power depends on the coating. The software looks up the power needed for each shade on the measured curve. The seven exposed levels and the blank still represent three coded bits per position. A separate [fainter-mark study](../shade_next/README.md) tested this idea with the original reader.

We used a conservative 14-position timing pattern for the long combined test. [Twelve also worked](../clock_next/README.md) on the older split layout. In the combined screening, the timing pattern, brightness settings, read count and data density interact. The individual gains cannot simply be added.

## Does moving the pickup actually help?

We compared 32 scans of the same written pattern, keeping the number of passes fixed. Each row below spans four model responses, one per layer, at 155 nm and 616 user bytes with 20-site timing marks. These are **short tests**. Each packet counts only if all the original bytes matched.

| Read positions | Exact packets after joint decoding |
|---|---:|
| Centred | 71/108 |
| −20 and +20 nm | 108/108 |
| −30 and +30 nm | 108/108 |
| −50 and +50 nm | 81/108 |

In the [first screen](results/side.csv), 64 and 128 centred scans reached 89 and 81 out of 108 respectively. One layer failed outright at 128. A different noise sequence and timing realization can dominate a small sample. These numbers give no general rule that extra reads hurt.

The two-position test above gave the two groups different timing disturbances. We repeated the comparison with **both readers using two groups of 16 scans**. We kept the common timing wobble identical between groups, seeded each pass independently of the photon draw count, and gave both readers the same number of input features. The [fresh comparison](results/paired.csv) reached **116/180** with both groups centred and **175/180** at ±25 nm. All four layer responses improved or tied. This supports a benefit from position under the modeled conditions. The leading 380 GB experiment also doubled the scan count to 64.

The [combined screen](results/combine.csv) used 12-site timing patterns. The 155 nm, 616-byte option recovered 144/144 in three short variants. At 636 bytes and 64 scans, the original contrast targets recovered 137/144 and fainter targets recovered 142/144. Reducing spacing to 150 nm with 596 bytes yielded 133/144 and 138/144. The most closely spaced layout was less useful than the one with a larger packet at 155 nm.

## What survived a full group?

One region for each of four layer responses was simulated. Each had nine groups containing 118 user packets and two repair packets. Every repair packet went through the same write and read simulation. The final comparison checked reconstructed data against the source bytes.

| Attempt | Payload on layers 0–1 / 2–3 | Contrast target on layers 0–1 / 2–3 | First pass | After joint decoding | Complete groups |
|---|---|---|---:|---:|---:|
| 386.13 GB | 636 / 616 | 100% / 70% | 941/4,320 | 4,165/4,320 | 27/36 |
| 379.96 GB | 616 / 616 | 100% / 70% | 1,794/4,320 | 4,310/4,320 | 33/36 |
| **379.96 GB** | 616 / 616 | 70% / 70% | 2,664/4,320 | **4,319/4,320** | **36/36** |

The [short check](results/guard.csv) was already unfavourable to 386.13 GB. The [long run](results/proof.csv) showed why. Layer 1 alone lost 143 packets. [Leaving more room for correction](results/room.csv) cut that to nine, but three groups each lost three packets, one beyond what could be repaired. [Fainter marks on both remaining layers](results/faint.csv) recovered all of their packets. The only remaining loss on layer 2 was repaired.

The three rows share file prefixes, settings on layers 2 and 3, and seeds. We retained the unmodified layer 2 and 3 results from the first row for the next two. That is a controlled comparison. Each long row represents one layout, and these rows are not three independent successes. The format parameters and local packet positions are known to this reader. The earlier variable-rate experiment also had to discover its payload size.

## How the software deals with an imperfect scan

**1. Learn from nearby marks.** The receiver fits a model from five known strips. It combines features from both radial views, then uses [the previous joint decoder](../joint_next/README.md) to revisit rejected packets using nearby marks. This step produced the main long results above.

**2. Estimate sideways drift.** After calibration we shifted both pickup positions by the same amount for a whole strip. The reader tries offsets between −15 and +15 nm. It interpolates the two views and adjacent rows, then chooses the offset for which the recovered values best match the brightness distributions of the five known strips. The receiver never sees the simulated shift. The interpolation uses a short neighbourhood and the simulator's periodic boundaries.

| Sideways shift | Before correction | After correction |
|---|---:|---:|
| 0 nm | 144/144 | 143/144 |
| +5 nm | 119/144 | 142/144 |
| +10 nm | 0/144 | 142/144 |

These [matched](results/drift.csv) [tests](results/recenter.csv) used the 616-byte layout with fainter targets on layers 2–3 only. A [new test](results/unseen.csv) recovered 141/144 for each of −8 and +13 nm. Because the adjustment can discard a good answer, we kept all already verified packets and retried failures only.

**3. Use information already known.** The local format tells the reader 32 bits of packet length and 32 bits of position. On a failed read, [the header retry](header.py) assigns those bits high confidence during decoding. The checksum and all file bytes stay unknown. It also allows additional iterations. The trial measures that combination, so the benefit from known bits alone is uncertain.

A [finer numerical grid](results/check.csv) recovered 141/144 with the earlier contrast on layers 0–1. All three misses were on layer 3. The [header-enabled trial](results/header.csv) recovered 144/144 with fainter targets throughout. On layer 3 the scan was identical, isolating the improvement from the extra decoding. An independent [fresh run](results/confirm.csv) on the ordinary grid recovered all 432 packets.

The [24-response test](results/panel.csv) covered six alternative coating fits per layer. With the 70% rule on all layers, it recovered 647/648 directly. The [targeted retry](results/rescue.csv) recovered the one miss from the same readings. This is a diagnostic rerun. These model fits share assumptions and give no measured success probability for retail blanks.

In a fresh comparison using 70% on all layers, [retrying the shift alone](results/fallback.csv) gave 142/144 at zero shift, 144/144 at −9 nm and 141/144 at +12 nm. [Combining both retries](results/hybrid.csv) produced 144/144 at each offset. The same source data were used at all three offsets. None of these sideways tests include the separate [simulated reflection from another layer](../drift_next/README.md).

## A separate long validation

We fixed the format before this [long validation](results/validation.csv). All layers used 616 user bytes, a 155 nm pitch, 14-position timing patterns, 70% target contrast and two groups of 32 scans at ±25 nm. The four earlier difficult coating responses were retained. Files, calibration, channel noise and tracking seeds were new. The timing disturbance was shared between both positions. After training, the simulator drew a new lateral shift uniformly between −10 and +10 nm for each of the 480 strips. The shift was constant across the strip and both positions. Only the channel received the true shift.

The initial decode recovered 678/4,320. The joint reader plus the two retries reached **4,317/4,320**. The receiver tried recentering on 159 strips. The three misses on layer 2 fell in different repair groups. All 36 groups and all **2,616,768 original user bytes** matched after repair. The second run is a fresh check of the technique on the same four coating models. Within-strip tracking changes, separate motion between views, different real materials and combined interlayer effects remain untested.

## Capacity and what remains unproven

Each nominal strip spans 12 rows of 1,596 sites. Four 14-position timing markers and ten guard sites per row leave 1,530 data sites. That is nine packets of 2,040 sites per strip. Each packet has 765 coded bytes made up of 616 file bytes, 12 bytes for length, checksum and local address, and 137 bytes of internal correction.

Using the ideal annulus from 24 mm to 58 mm radius, each layer can fit 145,202 complete sets of 127 strips at 160 nm across the row and 155 nm along it. Two strips probe the writing power, five train the reader, 118 carry user data and two carry recovery packets. Each of the nine packet positions forms its own group. Any two erasures in one group can be replaced if the rest are correct.

```text
145,202 × 4 layers × 118 data strips × 9 packets × 616 bytes
= 379,959,947,136 user bytes
```

The projection assumes every region can perform like the tested ones. It includes no reserves for defects, a filesystem, indexing the whole disc or finding unknown track positions. The decoder uses the expected local layer, pitch, timing pattern, size and addresses. We modeled a 405 nm optical head, 0.85 numerical aperture, eight states, 3 nm RMS placement scatter, 1% peak-power scatter and 10 ps pulse-duration scatter. The 380 GB result has **not** passed the older, tougher writing conditions. It depends on two controllable read positions, very stable tracking and access to raw intensities. Both optical views see the same recorded pattern. The simulation treats radial offsets as ideal shifts, uses a periodic patch and assumes the coating response remains stable. It cannot establish that a retail drive can write on the land, resolve eight brightness states or support this control.

## Try the saved scans

The [replay](replay.py) uses a separate fresh recording from the four hard responses. Each file contains aligned scan values for two read positions, five known training strips and three unknown packet strips. The receiver starts with the fixed geometry and format. It requires no original file bytes or hidden coating parameters. It recovered all 108 packets, totaling **66,528 user bytes**, and rejected a blank signal. This sample uses the joint reader without the motion and header extensions. [Replay log](results/replay.txt)

From the archive root, use Python 3.12 and the pinned [numerical dependencies](../shape-requirements.txt). The first command checks counts and geometry from saved results using only the standard library. The second compares a replay with the separate reference file. The third writes a new file without reading that reference.

```sh
python3 -B read_next/audit.py
python3 -B read_next/replay.py check
python3 -B read_next/replay.py decode read_next/results/record recovered.bin
```

### Regenerate the simulations

Use a separate extracted copy because these commands replace results. The last number limits worker processes. Temporary thermal tables are generated on demand. The [scan comparison](scan.py) and [follow-up tests](follow.py) use the earlier [optics](../paired_next/framed.py), [interleaving](../density_next/weave.py) and [joint reader](../joint_next/experiment.py). The [controlled paired scans](paired.py) share a common timing disturbance. [Recentering](recenter.py), [fallback](fallback.py), [known headers](header.py), [confirmation](confirm.py), [combined retry](hybrid.py) and [validation](validation.py) have separate entry points.

```sh
cd read_next
for s in side combine guard proof
do
  python3 -B scan.py "$s" 3
done
for s in room faint panel check
do
  python3 -B follow.py "$s" 3
done
python3 -B paired.py paired 3
python3 -B paired.py drift 3
python3 -B recenter.py recenter 3
python3 -B recenter.py unseen 3
python3 -B fallback.py 3
python3 -B header.py 3
python3 -B confirm.py rescue 1
python3 -B confirm.py confirm 3
python3 -B hybrid.py 3
python3 -B validation.py 3
python3 -B replay.py record
python3 -B replay.py check
python3 -B audit.py
```

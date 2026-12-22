# How close can the same disc get to 500 GB?

**427.60 GB is the leading layout for higher write errors. The highest complete short result was 455.79 GB.** Both use the original four-layer 128 GB BDXL blank model, 405 nm optics and eight shades. At 455.79 GB the short sample went from 144 correct packets to 27 when write scatter increased by one quarter. Two attempts near 500 GB recovered zero packets.

**The distinction between a sample and a disc matters.** The long experiment covers one set of 360 packet strips on each of four simulated layers. Its original file is 7,965,000 bytes. Each short screen covers three or four strips per layer. All capacities below are extrapolations in decimal GB. The only established rating of the physical disc here is still 128 GB.

[Compare all layouts](results/summary.csv) · [Long recovery totals](results/recovery.csv) · [Check the records](results/verification.txt) · [Replay log](results/proof.txt)

## How the reader improved

Imagine trying to read a tiny, blurry line of text photographed twice through a moving window. If the photographs are out of step, a dark stroke to one side can be mistaken for part of the letter in the middle. We used the known blur of the lens to estimate which parts of each photograph had slipped out of step. Looking at more of the text above and below helped us work out where each stroke belonged.

1. **Align the two views locally.** The simulated lens has a limit on the fineness of the patterns it can transmit. Misaligned scans create apparent detail outside that limit. The reader estimates small time shifts that reduce those inconsistencies, without seeing the simulated motion or file. It does this in overlapping windows, then interpolates between them.
2. **Use more of the surroundings.** A filter learned from known calibration marks now looks across 11 rows instead of seven and farther along each row. The calculations use higher numerical precision. Each layer keeps its own calibration. Both filters use the same pair of recordings.
3. **Reconsider doubtful shades.** A [second decoder](../precision_next/README.md) uses predictions from nearby marks and updated error-correction information. It spends more time calculating, with no additional optical passes for this particular step.
4. **Adapt when brightness changes.** The reader estimates the centre and spread of the brightness values in each strip, separately on the groove and the land. It uses those estimates to adjust the eight expected shades. If the result leaves gaps, it can also try the original calibration. This assumes the encoded marks have a fairly balanced mix of shades. These experiments used pseudorandom payloads.

### Same scans, different software

These are exact recovered packets out of 108 on identical saved observations within each row. All use 64 passes per row at the previous read speed. A 25% increase means that random errors grew from 1% to 1.25% in peak power, from 10 to 12.5 picoseconds in pulse length and from 3 to 3.75 nm of displacement on each axis. It does not mean a 25% boost in average laser power.

| Spacing and write error | Previous reader | Alignment and higher precision | Also use 11 rows |
|---|---:|---:|---:|
| 155 nm, original | 108 | 108 | 108 |
| 155 nm, 25% more scatter | 43 | **108** | **108** |
| 145 nm, original | 0 | 7 | **108** |

We [separated the software changes](results/controls.csv) using the [same scans](results/compare.csv). Using higher numerical precision alone gave 45/108 on the noisier recording and 0/108 at 145 nm. Using the wide filter and higher precision without realignment gave 106/108 and 31/108 respectively. That last jump from 31 to 108 at 145 nm is the clearest evidence that the timing change helped.

In a separate 145 nm test with **25% more scatter**, the wider filter with realignment recovered 37 of 108 packets. Applying the wider neighbour predictor to the same observations recovered all 108. At 140 nm and ordinary write error, even reading four times more slowly gave 105/108 after the extra decoding step. [Higher density trials](results/challenge.csv)

## How close did we get?

The table uses the circular packing estimate explained below. All rows except the long test are short screens. A miss here means we could not count the layout as a complete short recovery before group repair. The short screens contain no complete group, so we award no credit for hypothetical repairs.

| Projected GB | Spacing | Payload bytes, layers 0 to 3 | What happened |
|---:|---:|---|---|
| 427.60 | 145 nm | 632, 636, 616, 616 | Long run under increased scatter and drift, detailed below |
| 441.05 | 148 nm | 664, 672, 648, 648 | 108/108 twice at original scatter, 95/108 with higher scatter and drift |
| 442.88 | 140 nm | 632, 636, 616, 616 | 105/108 at original scatter |
| 450.86 | 145 nm | 660, 680, 648, 648 | 108/108, then 141/144 in a wider scene |
| **455.79** | 148 nm | 684, 684, 676, 676 | **144/144** at original scatter, **27/144** with 25% more scatter |
| 458.47 | 148 nm | 684, 700, 676, 676 | 99/108 at original scatter |
| 468.27 | 143 nm | 680, 692, 664, 664 | 82/108 at original scatter |
| 499.44 | 145 nm | 732, 732, 728, 728 | 0/108 at original scatter |
| 500.05 | 124 nm | 632, 636, 616, 616 | 0/108 at original scatter |

[Payload sweep](results/edge.csv) · [Independent 24-row trials](results/holdout.csv) · [Increased error at 455.79 GB](results/strongest.csv)

The 455.79 GB result represents 97,920 recovered file bytes. After the 458.47 GB trial struggled on layer 1, we shifted 16 bytes per packet back to error correction there. The next test changed the data, noise, surrounding rows and decoder too. We cannot assign the whole gain to those 16 bytes. We then repeated the 455.79 GB trial with the same file and random seeds, changing the scale of the three write errors. Recovery by layer fell from 36 each to 0, 12, 6 and 9. No extra drift was applied in this comparison. A 1% reserve would reduce the 455.79 GB estimate to 451.23 GB.

The two approaches to approximately 500 GB failed for different design reasons. Packing sites only 124 nm apart puts many more marks under the same optical blur. At 145 nm, assigning 728 to 732 file bytes to each 765-byte packet leaves just 21 to 25 bytes for internal correction after its 12-byte header. Neither trial sets a universal limit on what optics or coding could do.

### Check the simulated edges

The original simulator repeats a 12-row patch at the edges. A wide filter could get an artificial advantage from that repetition. We therefore rendered [a 24-row scene](band.py) with different random surroundings and scored only the middle 12 rows. At 145 nm and ordinary error the wide reader recovered 108/108. At 155 nm with 25% more scatter it also recovered 108/108. Both used the normal read speed. A four-times-slower 150 nm test with 25% more scatter recovered 108/108. [Wider scenes](results/band.csv)

A second 24-row test at 145 nm with 25% more scatter and normal read speed recovered **134/144**. This is a reason to keep the slower read and repair budget when pushing the density. The larger-scene tests used the two-position joint decoder, with expanded neighbour retries in the [fresh tests](holdout.py) and their [matched stress check](strongest.py). The long test uses a separate drift-aware decoder and a 12-row optical scene. We still need to test the whole combination on a wider scene.

The larger scene changes the optical rendering, timing alignment and wide filter. The later nonlinear correction and neighbour decoder still wrap some operations inside the middle 12 rows. This check reduces concern about the repeated patch. It does not reproduce a continuous physical spiral.

## Long run under simultaneous laser errors

We selected 145 nm spacing and the same layer payloads of 632, 636, 616 and 616 bytes used by the [400 GB layout](../capacity_next/README.md). The writer still uses a 2 ns pulse, seven written shades plus blank, and interleaved rows on the groove and land, 160 nm apart. The 405 nm, 0.85 numerical aperture pickup is unchanged. The four difficult nominal response models remain 140, 141, 152 and 255. These are hypothetical responses derived from the project's earlier fits.

* **Random variation.** Each mark gets independent errors in power, duration and position at 1.25 times the original standard deviations. This applies to calibration as well as file data.
* **Gradual drift.** Over 360 strips the average commanded power ramps from just above the calibrated value to 2% higher. This happens in all four layers. The simulated pickup also gets an independent sideways displacement from −10 to +10 nm per strip, common to its two views.
* **Read time.** We set the read speed to 0.96125 m/s, one quarter of the earlier speed. The two power probes retain the earlier speed. Each data row gets 32 passes 25 nm inside centre and 32 passes 25 nm outside. The slower read gives roughly four times the detected photons per sample at the same assumed read power. Any cumulative damage from the extra light is unknown. Up to two additional sets of 64 passes are allowed where packets are missing. The marks, displacement and shared timing disturbance stay fixed across rereads.

[All 1,440 strips](results/endurance.csv) · [Receiver and writer](endurance.py) · [Local adjustment](smart.py)

**All 7,965,000 file bytes matched after group repair.** The first 64 passes on each row yielded 12,882 of 12,960 packets. There were 78 gaps across 24 of 1,440 strips. Repeating only those strips took 34 extra sets of passes, 2.36% above the initial read count. This excludes seek time. The 21 remaining gaps occurred on just one layer, with at most two in any group. Each group can replace three.

| Layer | Before extra scans | After extra scans | Verified file bytes after repair |
|---|---:|---:|---:|
| 0 | 3,232 / 3,240 | 3,240 / 3,240 | 2,013,552 |
| 1 | 3,182 / 3,240 | 3,219 / 3,240 | 2,026,296 |
| 2 | 3,231 / 3,240 | 3,240 / 3,240 | 1,962,576 |
| 3 | 3,237 / 3,240 | 3,240 / 3,240 | 1,962,576 |
| **Total** | **12,882 / 12,960** | **12,939 / 12,960** | **7,965,000** |

The decoder accepted no incorrect packets in the run. This is one set per layer. An entire disc would require 53,685 such sets. Even rare unrepairable groups could prevent recovery of a whole archive. The experiment gives no measured disc-wide error rate.

A separate [retry using the surviving packets as calibration](refine.py) could recover 8 of the last 21 missing packets [from the existing scans](results/refine.csv). The successful long result above did not need this additional method.

### Checking a mistake in the offset estimator

In the original drift-aware estimator, one calculation subtracted the new brightness reference and added back the old one. This biased the estimated sideways shift at some offsets. The old calculation is preserved as an explicit replay option for the measurements that used it. New estimates use the same reference on both sides. We kept the two versions separate so the original result is reproducible.

On the [441 GB short trial](results/reference.csv) with increased scatter and a 2% power ramp, correcting the calculation improved 95 of 108 packets to 101 on the same observations. Seven remained missing. In the [long-run comparison](results/recalibrate.csv), we saved the first two strips per layer and every strip with gaps before extra scans. Among these 32 deliberately difficult or prefix strips, the change improved initial recovery from 210 to 222 of 288 packets. With the same stored extra observations it changed the total from 267 to 266. Correcting the reference helps in some cases and costs a packet in this aggregate. We report the original long run, with the initial estimator, unchanged. Only this subset was rerun with the corrected estimator. The [comparison script](recalibrate.py) does not select a shift by consulting correct file bytes.

## Converting the sample to GB

The same spacing between rows, calibration overhead, timing markers, local addressing and group repair allowance are charged throughout. Each strip covers 12 rows and 1,596 sites along the track. Nine packets each have 2,040 three-bit positions. That gives 765 bytes before internal redundancy, local headers and checksums. There are 18 groups of 180 packets per set, including three repair packets per group. Every 360 strips share two power probes and five public training patterns.

```text
One set on all layers = 18 × 177 × sum of the four packet payloads
                      = 7,965,000 bytes at the long test settings

A band of 12 rows is 1,920 nm wide.
One strip is 1,596 × 145 nm along the band.
Between 24 and 58 mm radius there are 17,708 complete bands.
Round down to whole strips in each band, sum, then divide by 367.
53,685 full sets × 7,965,000 bytes = 427,601,025,000 bytes
```

Pure area division gives 427.82 GB. Counting whole strips gives **427.60 GB**. Setting aside another 1% of the sets, rounded up, leaves **423.32 GB**. The reserve is illustrative. The calculation assumes a set can continue on the next band, at the same quality everywhere. A full-disc index, servo information beyond the local timing marks, real defect rates, filesystems, ageing, read fatigue, reflections between layers and calibration changes at boundaries remain unverified. The unmodified retail drive does not provide the assumed interface in this project.

## Try it from the saved data

Use an extracted copy with Python 3.12 and [the simulation dependencies](../shape-requirements.txt). The [audit](audit.py) itself uses only the Python standard library. The [replay](proof.py) provides two checks. Packet mode rebuilds the full file from the saved decisions, including their missing positions, using the group correction code. Optical mode starts farther back with the actual aligned simulated readings and public calibration patterns for the first two strips per layer. The optical prefix is 45,000 bytes. Deliberately removing four packets in one repair group also verified that the receiver rejects that failure. The recorded answers are used only for the check. Both decode commands accept a directory containing just the observation files.

```sh
python3 -B aperture_next/audit.py
python3 -B aperture_next/proof.py check
python3 -B aperture_next/proof.py optical aperture_next/results/record prefix.bin
python3 -B aperture_next/proof.py packets aperture_next/results/record recovered.bin
```

### Regenerate the measurements

Start with empty scratch directories in a separate extracted copy. The final number in most commands limits worker processes. The power probes and pilot images are deterministically regenerated when a long run is split into jobs. Their equality is checked when the jobs are combined. Decoder calibration is shared across all 360 strips. The worker split does not buy extra pilot space or supply the true power drift to the receiver.

```sh
cd aperture_next
python3 -B optical.py 3
python3 -B wavefit.py 2
python3 -B wavecompare.py 3
python3 -B wavecompare.py 2 controls
python3 -B explore.py 3
python3 -B band.py 2
python3 -B wavelength_trials.py 3
python3 -B edge.py 2
python3 -B fixedge.py
python3 -B holdout.py 2
python3 -B strongest.py 2
python3 -B endurance.py 7
python3 -B recalibrate.py 3
python3 -B refine.py 2
python3 -B proof.py record
python3 -B proof.py check
python3 -B audit.py summary
python3 -B audit.py
```

[Writer](optical.py) · [Timing model](wavefit.py) · [Receiver controls](wavecompare.py) · [Read-speed study](explore.py) · [Higher-density tests](wavelength_trials.py) · [Payload sweep](edge.py) · [Fresh larger patches](holdout.py) · [Drift recheck](fixedge.py) · [Timing recheck](recalibrate.py)

The [timing scores](results/timing.csv) and [signal grid](results/grid.csv) measure bit confidence before joint decoding. A higher score is better. The timing table includes the earlier single-precision fit, which sometimes produced poor scores when noise was reduced. The signal grid fits in double precision. Neither score directly establishes a capacity. The file and packet tests above determine which experiments passed.

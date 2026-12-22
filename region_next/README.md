# How few pulses can recover a larger file?

**Four pulses recovered an 8,729,640-byte file. Five gave the quickest successful scan of that file.** Both simulations used the 475.21 GB layout with 25% more random laser error. Three pulses worked on a smaller file. Two failed our stressed reader tests. These are the fewest successful counts tried at each size. A retail BDXL drive and disc have yet to demonstrate even one of these custom formats.

Think of shading a square with several light pencil strokes. Each stroke can average out a little wobble in the previous one. With fewer strokes, the shade becomes harder to tell apart from its neighbours. We can spend more time looking at it, or use clues from the squares we already recognize.

[All trials](results/summary.csv) · [Results by layer](results/layers.csv) · [Independent checks](results/verification.txt) · [Fastest scan](fast/report.csv) · [Both replay checks](check/verification.txt) · [Fast replay log](fast/replay.txt)

## The bigger test

The first two rows below are the same underlying file and a different simulated write for each pulse count. The last row uses an independent, smaller file. Each successful result matched the input byte for byte. Each recovery group can replace up to three missing packets.

| Pulses per written mark | File size | Packets accepted before group repair | Repaired | Complete groups | Mean reads per data row | Projected scan |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 8,729,640 B | 12,899 / 12,960 | 61 | 72 / 72 | 21.50 | 14.09 days |
| 5 | 8,729,640 B | 12,951 / 12,960 | 9 | 72 / 72 | 9.46 | 6.22 days |
| 3 | 484,980 B | 714 / 720 | 6 | 4 / 4 | 78.00 | 51.34 days |

The larger file is **18 times the old size**. It fills one complete calibration region on each of the four layers, around 0.00184% of the proposed disc. That stretches a single calibration over 360 payload strips per layer. It gives us one long example of gradual drift. All our comparisons on this file reuse the same data. They cannot tell us the failure rate across an entire disc.

### Where the five-pulse speedup came from

The first scan uses ten passes on layers 0, 2 and 3 and six on layer 1. Each pass count includes both viewing positions. A pair of adjacent strips shares a measurement. The reader can see which groups still have more missing packets than the three it can rebuild.

1. The first decoding attempt accepted 11,442 of 12,960 packets. Going straight to extra scans revisited 329 of 720 strip pairs. That approach recovered the file after 34 repairs and projects to **8.84 days** of laser travel.
2. Instead, the reader reconsidered uncertain bits using their neighbours and the checks shared by packets in the same group. That raised the count to 12,799 from the same light. This alone recovered 63 of 72 groups. All nine remaining problem groups were on layer 2.
3. The [first version](check/report.csv) revisited **40 of 720 pairs**, bringing those pairs up to 20 passes each. That supplied 152 more packets. Group repair filled the last nine gaps, at most one per group. The result was **6.28 days**, a 29% reduction in laser travel. Each group had at least two repairs to spare.
4. The [faster software](../quick_next/README.md) also ran the repair calculations. It uses a table to estimate the strength of each clue and compiles the loops that combine clues. Tiny rounding differences changed several borderline decisions. It accepted **12,831** packets before asking for light. Only **33 pairs** needed a second visit, all on layer 2. That recovered 120 more packets. Group repair again supplied nine, at most one per group. Laser travel fell to **6.22 days**, 30% below the original five-pulse scan. The improvement from 40 to 33 pairs could reverse on a different sample.

The [detached decoder](detached.py) made these decisions from the known training patterns and averaged, aligned optical observations alone. It requested additional observations only after the first software retry. A [separate check](check_replay.py) regenerated the reference, checked all accepted packets before and after each stage, verified the scan requests and compared all 8,729,640 bytes of each recovered file. The [first](check/recovered.bin) and [faster](fast/recovered.bin) versions used 789 and 782 input arrays respectively. The 792 distinct arrays in the recording folder contain the two read positions and known calibration patterns. Generating, registering and averaging raw sensor samples happens earlier.

### What four pulses cost

Four pulses save one write pass compared with five. The reader needed more light. It looked 24 times on three layers and 14 times on layer 1. A conventional retry schedule went as high as 96 and still left three groups incomplete. Adding software repair recovered the file after that longer scan. On the original first scans alone, row correction and group clues recovered every group in the shorter **14.09-day** projection. This saves 39% of the longer 23.24-day scan.

The four-pulse short schedule is a retrospective analysis. The code keeps only packets that had already passed on the first scan and reloads only the first measurements. The five-pulse result above also has a fresh replay that starts without any packet decisions.

## Finding the lower limit

In a separate short trial, we held the file, layout, error settings and 16 reads per row fixed and varied how often each nonblank site was exposed. We calibrated the power for each count. The first two counts used eight decoder rounds and the others used 18. The scores measure the first decoder without the later row correction.

| Write pulses | Packets accepted out of 720 | Groups recoverable out of four |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 146 | 0 |
| 4 | 545 | 0 |
| 5 | 684 | 1 |
| 6 | 708 | 3 |

Even six pulses left too many errors in one group on this sample. An [earlier six-pulse trial](../rapid_next/README.md) passed with a different file and read schedule. A [separate screen](../screen_next/README.md) tested 108 packets from the earlier file. These variations are why a clean result on a single file is weak evidence for an archive.

* **Three pulses.** We started with 64 reads and went up to 144 on selected pairs. The decoder accepted 705 packets, leaving nine gaps in the hardest group. Software recovered nine more packets and group repair supplied six. We have yet to test three pulses on the 18-times-larger file.
* **Two pulses.** Slowing the scan to one sixteenth of the usual speed and trying up to 192 passes improved the count to 441 of 720 after software repair. No group came back intact. The model did recover all 720 when detector noise and read timing errors were removed. That idealized control helps isolate the reader's role. It gives no practical scan time.
* **One pulse.** Even the ideal reader accepted only one packet with this writing model. This does not prove a fundamental limit for other coatings, pulses or decoders.

## What the model assumes

The [earlier optical design](../rapid_next/README.md) uses 405 nm light, 0.85 numerical aperture, 143 nm between sites and 160 nm between adjacent rows. Alternating rows run on the groove and on the land. Each site has eight possible shades including blank. The medium must let separate 2 ns exposures cool and accumulate predictably on the same site. Each pulse converts a fraction of the remaining unchanged material. The recorded pattern must stay stable throughout reading. We have no physical evidence that a 128 GB write-once BDXL coating supports these assumptions.

The extra 25% multiplies the standard deviations of pulse power, length and placement by 1.25. They become 1.25%, 12.5 ps and 3.75 nm per axis. It does **not** mean the laser power varies by 25%. Ten percent of the variance repeats across flashes. Each row on each pass also receives a fresh 5 nm random offset per axis. Power rises gradually by 2% over a region. Each pair has a random read offset between −10 and +10 nm. The four layer responses are simulated separately.

[Block generation](blocks.py) builds two 12-row payload strips in each periodic 24-row window. Each view covers the same pair of strips, from either −25 or +25 nm relative to the nominal centre plus the tracking offset. One half wraps around the simulated boundary. This replaces the earlier assumption that adjacent data scans could be reused with an actual paired simulation. A continuous spiral, changing neighbours at the boundary, focus changes and true cross-layer interference still need testing. The faster optical calculation checks against the previous full transform on the first pilot and first data pair per layer.

The row correction estimates residual shading differences separately by row from nearby tentative symbols. On the same four-pulse, 16-read example it raised the initial count from 545 to 649 of 720. The [reconsideration step](revise.py) propagates bit confidence through the existing check equations. It adds no new space to the layout.

## Counting space and time

A strip contains 12 rows of 1,596 sites. Each region budgets 360 payload strips, two for setting power and five to train the reader. Each layer has 18 groups of 177 data packets and three repair packets. Packet data sizes on layers 0 to 3 are 688, 676, 688 and 688 bytes. The annulus from 24 to 58 mm fits 54,436 whole sets of four regions under the existing circular-band convention. Multiplying by 8,729,640 gives **475,206,683,040 bytes** before extra defect reserves. The training windows include random neighbouring rows. If these need five dedicated extra strips per region, capacity falls to **468.83 GB**.

The scan estimate counts visits to each data row plus five training strips at the highest number of passes used per layer, then multiplies by 54,436 at 3.845 m/s. Charging the training neighbours separately raises the fastest five-pulse estimate to 6.32 days at the original region count. The projection assumes a single scanning spot and ideal access to every requested segment. It excludes seeking, spinning back to a segment, calibration motion, writing and CPU time. The [old 5.75-day estimate](../rapid_next/results/return5/reference_replay.txt) was for a smaller sample with six pulses and a different read schedule. We have yet to beat it on the larger test.

## Which part of reading is slowest?

**The software sets the pace.** The [fast replay](fast/replay.txt) took 105.18 seconds for 8.73 MB on four workers, about 83 kB/s. At that pace, 54,436 regions would take around 66 days to process. That simple extrapolation repeats program startup and training on every region. A streaming implementation could amortize some work. Sensor alignment, motion and other unmeasured costs would add work. Scanning and decoding could overlap. Adding 66 days and 6.22 days would assume they run sequentially.

To keep up with 6.22 days of laser travel, we'd need about 9.86 seconds of processing per region, a further 10.7-fold gain. On [layer 2](fast/times2.csv), the slowest worker spent 55.9 seconds on the initial pass including fitting, 44.3 on extra decoding and 4.5 on rereads. Even eliminating the rereads leaves most of the work. A useful next test would reuse the first pass's bit estimates in the repair pass. The current code computes some of them twice.

The [timing table](fast/timing.csv) includes the [original replay](check/replay.txt), a [second run](check/repeat.txt) and the compiled version. These are separate wall-clock measurements. System load varied enough to affect even the portions of code common to both. To isolate one change, the [paired benchmark](bench_repair.py) alternated which version ran first on 32 strips with incomplete packets from layer 2. After warming up both versions, [the same repair step](fast/benchmark.csv) took 17.81 seconds with the original code and 6.10 with the compiled version, **2.92 times as fast**. Both went from 151 to 202 accepted packets of 288 and every acceptance was correct. This times the first repair attempt with 24 rounds, excluding model fitting, alignment, cross-packet clues and loading. A separate [earlier benchmark](../quick_next/README.md) timed the initial strip decoder.

## Reproduce the results

Use the project Python environment from the repository root. These checks rebuild the expected data and audit the saved results. The longer replay below recomputes the read decisions from the saved observations in a new directory.

```sh
python3 -B region_next/audit.py
python3 -B region_next/check_replay.py
python3 -B region_next/timing.py
work=$(mktemp -d)
python3 -B region_next/detached.py range5 region_next/recording "$work" 4
python3 -B region_next/check_replay.py "$work"
fast=$(mktemp -d)
python3 -B region_next/detached.py range5 region_next/recording "$fast" 4 --fast
python3 -B region_next/check_replay.py "$fast"
```

Run `python3 -B region_next/bench_repair.py` in a separate copy to repeat the alternating benchmark. It updates the benchmark CSV with local times.

To regenerate the simulated writes and scans use a fresh copy of the project. These commands use substantial CPU and several GB of scratch space. Regeneration can change timings and borderline numerical decisions. The archive omits the intermediate scratch files.

```sh
for n in 1 2 3 4 5 6; do python3 -B region_next/blocks.py test "$n" 4 10; done
python3 -B region_next/area_rx.py 4 1 2 3 4 5 6
python3 -B region_next/rowfix.py 4 1.0 0 2 3 1
python3 -B region_next/ideal.py 1 2 3 4
for tag in slow2 long3; do
  python3 -B region_next/area_run.py 2 "$tag"
  python3 -B region_next/revise.py "$tag" 2 final
done
for n in 4 5; do
  python3 -B region_next/blocks.py full "$n" 4 180
  python3 -B region_next/area_run.py 4 "range$n"
  python3 -B region_next/revise.py "range$n" 2 1
done
python3 -B region_next/revise.py range4 2 final
python3 -B region_next/audit.py build
```

# Three pulses and a faster four-layer reader

**Three pulses recovered all 8,729,640 bytes at 25% higher random write error.** This is the fewest pulses that have recovered that file so far. Five pulses still read much faster. The previous [two-pulse trial](../region_next/README.md) failed with a smaller file, even with a very slow noisy reader. We did not try two on the larger file. The physical minimum is unknown.

All results here use one file simulated at a projected density of **475.21 GB per disc**. The sample covers one region on each of four layers, about 0.00184% of a disc. Repeating an experiment on the same file tests the decoder and the read schedule. It gives no additional independent samples of the material.

[Summary](summary.csv) · [Layer results](layers.csv) · [Decoder times](timing.csv) · [Verification](verification.txt) · [Previous large-file test](../region_next/README.md)

## Spending write pulses to save read time

Think of a pencil drawing shaded with light strokes. When the pencil wanders randomly, more strokes can make the final shade more predictable. With fewer strokes, the reader needs a better look to separate similar shades.

| Write pulses per nonblank mark | How the reader worked | Correct groups | Repeat visits to paired areas | Projected laser travel |
|---:|---|---:|---:|---:|
| 3 | 64 passes on each layer | 72 / 72 | 0 | 41.93 days |
| 4 | [Earlier large-file test](../region_next/results/summary.csv) | 72 / 72 | 0 | 14.09 days |
| 5 | [Earlier best](../region_next/fast/report.csv) | 72 / 72 | 33 | 6.22 days |
| 5 | Start light, add six passes in difficult areas | 72 / 72 | 358 | 7.21 days |
| 5 | Start light, add two passes in difficult areas | 72 / 72 | 410 | **5.99 days** |
| 5 | Give the four layers 10, 6, 12 and 10 passes up front | 72 / 72 | 0 | **6.22 days** |

A write pulse lasts 2 ns. A read pass is a separate look at a row of the recorded pattern. Each pass count includes both viewing positions combined. A repeat visit means covering one paired area again after its initial allocation of passes. Zero repeat visits can still mean many full scans.

### How the three-pulse file came back

The [three-pulse run](three/replay.txt) used a fresh simulated write of the same payload with power calibrated for three pulses. The first decoder accepted 12,366 of 12,960 packets. Reconsidering the weaker bit estimates added 570, bringing that count to 12,936. Ordinary group repair replaced the final 24, all on layer 1. Every group had at least one spare repair left. The [recovered file](three/recovered.bin) matched the source byte for byte. The reader was allowed to go as high as 144 passes in selected areas. It never requested them.

The [previous short test](../region_next/README.md) needed up to 144 passes. The longer file uses a different random seed and spreads each recovery group through the region. Those changes prevent us from attributing the improvement to file size alone.

### Why I would use the fixed five-pulse schedule

The [first attempt](first5/run.txt) began with 8, 6, 10 and 8 passes on the respective layers. Adding six passes on affected areas cost more travel than the previous reader. The [smaller increments](staged/run.txt) kept that starting allocation, spent fewer decoder rounds on the eight-pass observations and revisited difficult areas with two extra passes. On layer 2, 585 packets were missing after the first ten passes. Returning to 116 of 180 areas reduced that to 162. Software recovered all 162. Across all four layers this schedule rebuilt nine packets, using all three ordinary repairs in the hardest group.

The [fixed schedule](gpu/replay.txt) spends the maximum used by that second schedule everywhere on each respective layer. This costs about 5.6 additional hours over a whole disc under the ideal travel model. In exchange it avoids 410 return visits per region, and makes the read pattern predictable. If the extra delay per return averages more than about **0.90 ms**, those 5.6 hours disappear. That is a break-even calculation. The model has no measured mechanical delay and a real drive may combine adjacent visits.

## Speeding up the software

The [profile](profile.txt) showed substantial time going into the repeated packet checks, the estimate of light from neighbouring marks, and the alignment of readings. We changed three things.

* **Keep the first estimates.** The [new reader](reuse.py) saves the strength of each tentative bit and the optical estimates for damaged strips. Repair can use those immediately, skipping a second training and alignment step. When more than 430 packets on a layer are missing it can request more light first. It stops a series of software attempts when the last one supplied fewer than ten additional packets. These thresholds are engineering choices on this sample.
* **Estimate overlapping marks together.** The [CPU implementation](../kernel_next/README.md) processed eight positions at once. Its neighbourhood correction ran 1.95 times as fast in a paired benchmark. All 44,892,288 compared output values were identical.
* **Give independent packets to the GPU in batches.** The [M5 benchmark](../metal_next/README.md) found a 5.09-fold speedup for the initial error checks alone in a batch of 288 packets. The larger decision loop ran 1.40 times as fast on 32 strips. The [four-layer version](metal_batch.py) uses 32 strips per full batch, the correct layer address, and a different error-correction graph for the shorter packets on layer 1. The CPU still handles the optical estimates and later repair.

An early GPU timing used an incorrect packet size that left out the four-byte address. We discarded that timing. The corrected graphs include the address and eight framing bytes, with 5,600 input bits on layers 0, 2 and 3, and 5,504 on layer 1. Each encoded packet uses 6,120 bits. The GPU uses 32-bit arithmetic, so it can accept a different set of marginal packets from the CPU. We check the data in each accepted packet before reporting recovery.

### Timing the whole region

A four-worker [CPU run](cpu/replay.txt) and a [hybrid GPU run](gpu/replay.txt) decoded the same five-pulse file from identical observations, with 10, 6, 12 and 10 read passes. They ran consecutively on this Mac. Neither acquired any new signal. The two readers accepted different borderline packets. Each reached 12,956 checked packets and used four group repairs. The [hybrid result](gpu/recovered.bin) and [CPU result](cpu/recovered.bin) matched every byte of the regenerated reference.

| Four-layer replay | Seconds for 8.73 MB | Projected decoding time at that pace |
|---|---:|---:|
| [Earlier five-pulse design](../region_next/fast/timing.csv), different read schedule | 105.18 | 66.27 days |
| Updated CPU | 64.89 | 40.88 days |
| Updated CPU with Metal for the first packet checks | 56.33 | 35.49 days |

The full hybrid run took 13.2% less time than the updated CPU run. These are single timings, sensitive to competing work. An [initial hybrid trial](gpufirst/replay.txt) took 81.76 seconds under concurrent load. The difference from the previous 105-second design also includes changes to read scheduling, cached estimates and neighbourhood computation. Attributing that whole gain to Metal would overstate its effect.

The measurement starts before opening the four workers and ends after the recovered file is written. It includes training, decoding, repair and loading saved arrays. The input already incorporates simulated sensor noise and initial alignment. No time for generating raw optical samples is counted. The long projection repeats worker startup and training 54,436 times. A streaming version could share some of that work. To keep up with the 6.22-day fixed scan schedule requires about 9.88 seconds per region, around 5.7 times faster than this hybrid run. Reading and processing can overlap.

The [sensor simulator](../synth_next/README.md) also ran 1.44 times as fast on the matched sample. This saves research time when generating noisy observations. It does not speed up laser travel or decoding of saved observations.

## What remains hypothetical

The simulation uses the [previous layout and error model](../region_next/README.md). It assumes the coating on an existing four-layer 128 GB blank supports eight stable optical shades, including blank, on grooves and on the lands between them. Repeated exposures must accumulate changes after cooling, and the head must return very accurately. We have no physical measurements establishing this.

The 25% increase applies to the standard deviations of power, duration and placement, bringing them to 1.25%, 12.5 ps and 3.75 nm per axis. Ten percent of the variance persists across write passes. The model adds 5 nm random row displacement per axis on each pass, 2% gradual power drift and a random tracking offset of up to 10 nm per paired area. The four optical layers are simulated separately. Continuous spiral tracking, cross-layer interference, overheating, damage from repeated reads and the long-term stability of the shades need physical evidence.

A capacity of 475,206,683,040 bytes assumes 54,436 regions like the one tested. The area estimate includes calibration and recovery data. It assumes training windows share neighbouring space. Charging five more strips per region for dedicated training neighbours leaves about 468.83 GB. Travel estimates include reader calibration, assume 3.845 m/s, and omit seeks, processing, real mechanical losses and write time. Every result uses a single four-layer layout, with no change to the disc size or nominal wavelength.

## Verify or rerun

The quick checks work from the included files without a GPU. Use Python 3.12 and the [project packages](../shape-requirements.txt). Run commands from the project root with assertions enabled.

```sh
python3 -B sprint_next/audit.py
python3 -B kernel_next/audit.py
python3 -B synth_next/audit.py
python3 -B metal_next/audit.py
```

The [audit](audit.py) regenerates the source, encodes the 72 groups, checks all recorded packet acceptances and the location of every return visit, reruns group repair and compares the recovered bytes. To repeat the full five-pulse decoder from saved observations, use fresh output paths. The second replay needs an Apple GPU, Metal and Clang. The CPU version can fall back to the original neighbourhood kernel if the compiler is unavailable.

```sh
tmp=$(mktemp -d)
python3 -B sprint_next/reuse.py steady packed replay "$tmp/cpu"
python3 -B sprint_next/audit.py "$tmp/cpu" steady
python3 -B sprint_next/reuse.py steady metal replay "$tmp/gpu"
python3 -B sprint_next/audit.py "$tmp/gpu" steady
cmp "$tmp/cpu/recovered.bin" "$tmp/gpu/recovered.bin"
```

The five-pulse decoder reads known calibration labels and averaged, aligned sensor arrays under the previous recording folder and the new views folder. It never needs the source, original packet decisions or exact written marks. The saved inputs cover the schedules actually requested. Different floating-point decisions on another machine can trigger a request for an unsaved observation. The two other schedules use `short packed replay` and `staged packed replay` in the same commands. Pass the mode to the audit as well.

To regenerate the noise and the three-pulse write from scratch, use a fresh extracted copy. These runs take minutes and use several GB of additional scratch space. The three-pulse test records the received packets, schedules, recovered bytes and reference. Its intermediate noisy optical samples are regenerable and excluded from the archive.

```sh
python3 -B region_next/blocks.py full 3 4 180
python3 -B sprint_next/triple.py
python3 -B sprint_next/audit.py sprint_next/three three
python3 -B region_next/blocks.py full 5 4 180
python3 -B sprint_next/short_scan.py
python3 -B sprint_next/reuse.py staged packed generate staged
python3 -B sprint_next/reuse.py short packed generate first5
```

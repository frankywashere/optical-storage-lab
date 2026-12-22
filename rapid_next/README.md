# Can we keep 475 GB and speed up the reader?

**The 475.21 GB layout passed three small simulated file tests at 25% higher random write error, conditional on repeated exposure working.** The file in each trial was 484,980 bytes. The strongest test added a 5 nm random offset to every row on each write pass. Eight reads followed by selective retries recovered all 720 packets. Projecting the laser travel gives 5.75 days if adjacent rows can share readings, or 11.50 days if every neighbouring row needs a separate scan. The research software adds considerable time.

I would use that eight-read schedule for the next simulation. It left three spare repair packets per layer on the third file. The faster four-read start used the entire allowance on two layers on the second file. No actual blank or drive was tested.

[Measurements](results/summary.csv) · [Layer details](results/layers.csv) · [Independent checks](results/verification.txt) · [Earlier single-pulse design](../robust_next/README.md)

## The change that mattered

Think of shading a square with several pencil strokes. One pass might be too dark, another too light. If the coating remembers each small change, the average can be much closer to the intended shade. If the writer drifts in the same direction every time, repeating it provides little benefit.

The 128 GB BDXL model keeps four layers, 405 nm light, 0.85 numerical aperture, eight shades including blank and 143 nm between sites along a row. Alternating groove and land rows are 160 nm apart. The same spots must accept **six weaker 2 ns pulses on separate write passes**, with cooling between them. The writer first tests a known range of powers on each row type and picks seven nonzero commands. No extra physical layer or recording area was added.

The [power table](results/commands.csv) gives 66.5% to 87.7% of the single-pulse power per flash. Six passes therefore deliver about **4.0 to 5.3 times as much total incident energy** per intended shade at the nominal duration. The writer travels over each row six times. The simulation assumes each visit acts on the remaining unconverted material and leaves earlier changes intact. Heat damage, changes in absorption after an earlier pulse and a hard threshold for permanent conversion could invalidate that assumption. A retail write-once coating might stop responding after the first pulse.

We also tried [changing the single pulse](../drive_next/README.md). A revised spacing between the grey levels improved the bit scores slightly but recovered zero of 36 test packets. [Changing read time alone](../swift_next/README.md) cost packets even at the original laser precision. On the original 475 GB file with 25% higher scatter, the full slow one-pulse control left **all 720 packets missing** after attempted recovery. The improvement depends on the new write model.

## What came back

Every row uses the same +25% setting on random power, pulse duration and placement errors. The second and third files also repeat 10% of each error's variance across the six visits to a mark. These are three different files. Replaying a file with different read schedules adds no new file to that count.

| File and write conditions | Read schedule | First accepted | Accepted after rereads | Group repairs | Laser travel in days |
|---|---|---:|---:|---:|---:|
| A, one pulse | 64 at 1/32 speed | 0 | 0 | Failed | 1,341.87 |
| A, six independent pulses | 16 | 720 | 720 | 0 | 10.48 |
| A, six independent pulses | 8 | 720 | 720 | 0 | 5.24 |
| A, six independent pulses | 4 then up to 6 | 598 | 720 | 0 | 3.15 |
| B, some errors repeat | 16 | 720 | 720 | 0 | 10.48 |
| B, some errors repeat | 8 | 717 | 717 | 3 | 5.24 |
| B, some errors repeat | 4 then up to 8 | 375 | 714 | 6 | 3.62 |
| B, same marks, faster filter | 4 then up to 16 | 375 | 717 | 3 | 3.70 |
| C, some errors repeat and 5 nm row offsets | 8 then up to 16 | 693 | 720 | 0 | 5.75 |

The fast schedules run at 3.845 m/s. Counts are out of 720. The last column includes the five reader calibration strips, assumes the reader can reuse neighbouring measurements and excludes software. The first row shows how long scanning would take even though decoding failed. All successful rows matched every source byte after repair.

File C is a separate challenge with a new random seed. We added a displacement common to a whole row drawn independently for every visit in both directions with 5 nm standard deviation. Seven of 80 strips needed eight more reads. After those retries the reader had all 720 packets. [Layer 0 log](results/return5/log0.csv) · [Layer 2 log](results/return5/log2.csv) · [Layer 3 log](results/return5/log3.csv)

File B required 60 extra strip visits under the four-read schedule. Three of those visits were second retries. The reader accepted 714 packets and replaced three missing packets on each of two layers. A single additional gap on either of those layers would exceed the ordinary repair budget. The eight-read schedule needed all three repairs on just one layer. Sixteen reads left all repairs unused.

## Why a lower read count is plausible in this model

The reader sees each row from positions 25 nm to either side. Four total reads means two from each position. An extra pair of reads adds one at each position. The decoder keeps packets that pass their address and checksum checks. For each layer it stops when at most three packets are missing, otherwise it requests more light only for the strips still missing packets. The model charges for acquiring the extra training passes too.

For a fair comparison we generated up to 64 simulated passes on the same written marks. The detector sees aligned averages computed separately from the first requested passes. It cannot see later passes when deciding to retry. The [replay](replay.py) takes just the averaged recordings it requested and the public training symbols. A separate process checks the decoded file against the original. The [audit](audit.py) checks the records, accepted bytes, repair outcomes, saved inputs, matching masks and common read prefixes.

The old schedule required 64 passes at 1/32 speed. The new eight-read schedule traverses the payload **256 times faster**. For file C with retries the payload factor is 235.4, or about 233 when counting reader calibration on both sides. Payload travel alone changes from 1,323.48 days to 5.62 days. Counting calibration on both sides gives 1,341.87 and 5.75 days.

Those figures assume a single spot with continuous sequential travel. The reader examines a window of 24 rows to recover the middle 12. Reusing overlapping measurements is an optimistic assumption. The independently generated windows in this experiment do not demonstrate that reuse. Reacquiring all 24 rows doubles the travel estimate. Both estimates omit seeking, spinning back around for isolated retries, changing layers, finding focus, data transfer and decoding. The two power probes are a write-time expense.

## How fast the computer was

The reader originally built a large table of nearby samples for every mark. The [faster implementation](fourier.py) applies the trained filter to an entire strip at once using a Fourier transform. The [filter test](results/fourier.csv) compared 3,064,320 standardized values on 20 strips. All differences were below 0.000000000002. That calculation alone took about one sixth to one seventh as long.

On a [four-worker replay of file A](results/lean/timing.csv), the full software time fell from **21.70 to 13.34 seconds**, about 39% less. Both returned 484,980 bytes. These are single local timings in fresh processes with warmed numerical caches. They include loading the saved averages, learning from the training strips, decoding and writing out the result. They exclude simulation, generating the averages, copying inputs and scoring. This gives about **36 kB/s** on that sample. A production system would have to decode much faster to keep up with the modeled scan. Multiplying these times by the number of groups on a disc would charge process startup and calibration far too often.

The [separate file C replay](results/return5/reference_replay.txt) with the original software took [28.60 seconds](results/return5/timing.csv), including seven strip retries. The laser travel for those windows would be 1.39 seconds if it had to visit all 24 rows. Faster software and amortizing the detector training cost are essential before any full-disc timing claim.

The tiny change in arithmetic mattered on file B. A replay with the faster filter asked for a 16-read observation unavailable in the original four-read recording. We ran the schedule again with permission to take another measurement. On [one strip of layer 2](results/turbo/log2.csv) six packets remained missing at eight reads, compared with three in the [original decoder](results/sprint/log2.csv). The extra visit fixed all six there. The full file matched with three group repairs on layer 3. This brings the travel estimate to 3.70 days compared with 3.62 for the original. The two schedules share identical input averages wherever both requested them.

## What could break this result?

* **Repeated changes to a write-once coating.** The [write model](overlay.py) converts a fraction of the remaining material with each exposure. If a single exposure would change a fraction `p`, it leaves `1 − p` unchanged. We multiply the six remaining fractions at each point and subtract the product from one. This extends the single-pulse thermal model. It assumes the same absorption, heating and reaction profile on later visits. A separate [sensitivity check](results/sensitivity.csv) reduced the effectiveness of passes two through six to 10% in dose units. The initial bit score averaged 0.824 across four strips, down from 0.909. This score measures confidence in individual bits before packet correction.
* **Recurring errors.** The original modeled standard deviations were 1% in power, 10 ps in pulse duration and 3 nm on each axis. Every flash here uses 1.25%, 12.5 ps and 3.75 nm. There is also a gradual 2% power increase across the file and a random read displacement of up to 10 nm per strip. When 10% of the variance repeats, averaging six input errors would leave half the single-flash standard deviation. The mark response itself is nonlinear. When all random input errors repeated the initial mean bit score fell to 0.792. At 50% shared variance the short eight-read test recovered zero of 36 packets.
* **Returning to a moving row.** In the [separate short check](results/registration.csv) with independent pulse errors, the inner decoder recovered 36/36 packets at zero extra row error, 33/36 at 5 nm and 0/36 at 15 nm. These are two strips each on layers 0 and 2, with no group repair. They give a warning about sensitivity. They do not establish a precise threshold. File C tests all four layers with 5 nm additional displacement and partial correlation together.
* **Scale.** The four coating models are simulated separately. The model omits changes in absorption between layers, adjacent-layer echoes, abrasion, aging, read damage and full-disc mechanics. Sample windows use simulated surrounding data and periodic boundaries. The eight shades, writable land, timing and positioning remain assumptions about a custom system.

## Capacity accounting

Each layer has one test group of 20 strips with nine packets per strip. Three packets are for group repair, leaving 177 for data. The file has 177 × (688 + 676 + 688 + 688) = 484,980 bytes. The [capacity calculation](audit.py) counts only whole strips in circular bands from 24 to 58 mm radius. Each 12-row strip has 1,596 sites per row. The projection assigns two power probes and five known reader strips per 360 packet strips, or 18 groups. There are 54,436 such sets per layer. Multiplying 54,436 × 18 × 484,980 gives **475,206,683,040 bytes** before extra filesystem, tracking or defect allowances.

One sample covers only one eighteenth of a calibration region per layer and about one millionth of the proposed disc. We applied the entire power ramp over the short sample. Calibration remaining valid for all 360 strips is still untested at this density. **If we must recalibrate every 20 strips, the estimate falls to 358.85 GB.** Testing the full 18 groups with a single calibration is the most valuable next check on the capacity estimate. The longer [427.60 GB test](../aperture_next/README.md) used different settings.

## Reproduce the checks

Use Python 3.12 with the [project dependencies](../shape-requirements.txt) from the extracted project root. The first command checks the saved packet records and schedule. The others independently decode using only recorded signals and known training patterns in the input directory. Timing runs replace local timing logs, so use a working copy.

```sh
python3 -B rapid_next/audit.py
python3 -B rapid_next/detach.py 4 return5 verify lean scout sprint turbo
python3 -B rapid_next/time_reader.py lean 4 reference fft
python3 -B rapid_next/time_reader.py return5 4 reference
```

Regeneration takes several GB of scratch space. Start with an extracted copy that has no prior scratch data. The fast and lean schedules use file A. Fresh, verify, sprint and turbo use file B. Return5 uses file C. Scout starts at four reads on file A. The turbo schedule uses the faster filter. Different numerical libraries may affect borderline iterations.

```sh
python3 -B rapid_next/accelerate.py
python3 -B rapid_next/core.py
python3 -B rapid_next/overlay.py 3
python3 -B rapid_next/burst.py 4 six repeat shifted
python3 -B rapid_next/commands.py
python3 -B rapid_next/readout.py cal six 1
python3 -B rapid_next/rapid_protocol.py 4 fast lean fresh verify scout sprint turbo return5
python3 -B rapid_next/sensitivity.py 2
python3 -B rapid_next/registration.py 3
python3 -B rapid_next/fourier.py
python3 -B rapid_next/audit.py build
```

Additional evidence includes the [initial exposure comparison](results/exposure.csv), the [speed screen](results/six_screen.csv), the [eight-read replay of file B](results/verify/replay.txt) and the [four-read replay of file B](results/sprint/reference_replay.txt). Seeds before adding the layer identifier are 11,130,000, 12,150,000 and 13,510,000 for files A, B and C. The original single-pulse control and file A use exactly the same source bytes.

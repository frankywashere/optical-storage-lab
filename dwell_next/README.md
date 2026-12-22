# Can longer exposure rescue the 455.79 GB layout?

**At 32× read time, the best single setting recovered 56 of 144 packets.** The 4× reference recovered 27. Keeping every packet that any of the four read times recovered raises this to 62, still leaving 82 gaps in the same 97,920-byte sample. These results use the [455.79 GB layout](../aperture_next/README.md) with 25% more random write scatter. The underlying medium and pickup remain the same.

Imagine photographing the same page with a longer exposure. The photograph can show more detail in a faint letter. If two strokes ran together when the page was written, every exposure sees the same distorted strokes. Here we changed how long the reader observes the marks while keeping the physical marks fixed.

## What the same marks gave back

All rows below use the same four-layer simulated sample of 144 packets, containing 97,920 file bytes. Each layer has four strips of nine packets. The read-time factor refers to an original linear speed of 3.845 m/s. The earlier high-density test already allowed four times the original time. The 32× setting is eight times slower than that baseline. Each setting keeps 64 passes per row.

| Time factor | Speed in m/s | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Exact packets | Exact file bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4× | 0.9613 | 0 | 12 | 6 | 9 | 27/144 | 18,348 |
| 8× | 0.4806 | 0 | 9 | 12 | 9 | 30/144 | 20,352 |
| 16× | 0.2403 | 7 | 9 | 18 | 12 | 46/144 | 31,224 |
| 32× | 0.1202 | 8 | 12 | 21 | 15 | 56/144 | 38,016 |

The 32× result adds 32 packets the 4× setting missed and loses 3 of its successes, a net change of +29. We also counted unique packet positions that passed at any speed. Retaining successful packets after the 4×, 8×, 16× and 32× readings in order would yield 27, 39, 52 and 62 packets. The final total represents 42,120 user bytes. This is a union of packet decisions. The decoder did not merge analogue signals from different settings or receive credit for group repair.

We reproduced the earlier 4× packet counts in all four layers. The four tests reported no accepted incorrect packets, no clipped write commands and no detected timing slips. They reuse a single file and pattern of write errors, so these are matched comparisons on one simulated sample.

[Exact counts, overlap and read times](summary.csv) · [Packet gaps and matching checks](measurements.csv) · [Original comparison at 4×](../aperture_next/results/strongest.csv)

## What stayed the same

* We used the [earlier high-scatter test](../aperture_next/strongest.py) with the [same reader](../aperture_next/holdout.py). The medium is the same model of a four-layer 128 GB BDXL blank. Optical wavelength is 405 nm. Positions are 148 nm apart along each row and 160 nm apart across staggered rows. The eight states include blank. File payloads are 684, 684, 676 and 676 bytes in layer order.
* The [scene](../aperture_next/band.py) has 24 rows. The reader sees all 24 and decodes the middle 12. Five known strips train the reader separately at each speed. The power probes still use the original speed. The two viewing positions are 25 nm either side of centre. Both share the same simulated strip displacement and a common timing disturbance. Each view gets 32 passes. The [alignment](../aperture_next/wavefit.py) and [expanded neighbour retries](../precision_next/precision.py) use the same algorithms for all read times.
* Write scatter is 25% above the nominal standard deviations. This means 1.25% peak-power variation, 12.5 ps pulse-duration variation and 3.75 nm placement variation per axis. There is no added power drift across strips. Larger systematic shifts are a different problem.
* We regenerated every scene from the seed 8,820,000 plus its layer model ID, respectively 140, 141, 152 and 255. The saved signatures check that the source packets and the optical masks from all five training strips and four file strips match across speeds for each layer. Both optical views of a strip get the same mask. The decoder only uses the known local format and pilot strips. Scoring checks each recovered packet against the original bytes.

## What a slower read changes

At constant modeled read power the [expected number of detected electrons](../drive_channel.py) per sample grows with exposure time. The [read-channel bandwidth model](../paired_next/framed.py) also depends on speed. The same initial random seeds yield different photon counts as the expected signal changes. Electronic noise and disturbance patterns remain in the model. This comparison cannot separate those effects. Real media might be sensitive to the extra exposure.

The geometry still has 52,596 sets of 367 strips per layer under the [circular packing assumption](../aperture_next/README.md). Each set on all four layers holds 18 × 177 × 2,720 user bytes. The resulting 455.79272832 GB describes the proposed layout. These short tests cover no complete repair group and cannot establish whole-disc recovery.

A time estimate illustrates the cost. A strip spans 1,596 × 148 nm along each of 12 payload rows. A single spot scanning those rows 64 times at the 4× speed needs roughly 0.189 seconds per strip, counting only useful travel. Applying this to the 360 packet-bearing strips per set across all four layers gives **165 days** for a complete scan at 4× and **1,323 days** at 32×. These are deliberately simple serial estimates. They assume a continuous stream of adjacent strips, one spot, no additional passes for neighbouring rows, and no time spent on training, seeks or computation. They do not predict an actual drive's throughput.

## Reproduce this comparison

From the project root, the first command checks the saved measurements with the Python standard library. To rerun the simulation, use the other commands in a separate copy with the [numerical dependencies](../shape-requirements.txt). They replace both CSVs.

```sh
python3 -B dwell_next/audit.py
python3 -B dwell_next/slow_read.py
python3 -B dwell_next/audit.py build
```

[Read-time test](slow_read.py) · [Audit and summary](audit.py)

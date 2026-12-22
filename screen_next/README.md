# How many write passes does the 475.21 GB layout need?

[Packet summary](summary.csv) · [Strip results](results.csv) · [Reference file and assumptions](../rapid_next/README.md)

**Six visits to each written mark recovered all 108 sampled packets with 16 reads.** Five visits recovered 105, with all three gaps in the first strip of layer 0. Even if the rest of that layer’s 20-strip group were perfect, those gaps alone would use all three ordinary repair packets. Four visits left nine gaps on layer 0 and twelve on layer 2.

| Write passes | Packets at 8 reads | Mean bit score | Packets at 16 reads | Mean bit score |
|---:|---:|---:|---:|---:|
| 1 | 0/108 | 0.665 | 0/108 | 0.697 |
| 2 | 0/108 | 0.764 | 0/108 | 0.794 |
| 3 | 6/108 | 0.802 | 27/108 | 0.829 |
| 4 | 33/108 | 0.824 | 84/108 | 0.853 |
| 5 | 76/108 | 0.840 | 105/108 | 0.869 |
| 6 | 99/108 | 0.849 | 108/108 | 0.877 |

All accepted packets matched their source bytes. Layer 1 recovered all 27 packets at four visits and 16 reads. Using six, four, five and five visits on layers 0 through 3 respectively would save one in six write passes on average. That combination was selected after seeing these results. Test it on fresh data before treating it as a useful saving.

## Matched comparison

Think of building a shade with several light pencil strokes. If your hand wobbles differently each time, the strokes can average out. If all the strokes land in the wrong place together, part of the error stays. This test varies the number of strokes on the same marks.

* We reused [File C](../rapid_next/results/return5/) and sampled strips 0, 9 and 18 out of 20 on each of four layers. This covers 108 packets or 73,980 distinct payload bytes, at +0.1%, +1.0% and +1.9% across the power ramp. These are three points in one file. Results at different pulse counts and read counts reuse those same bytes.
* The simulation keeps 405 nm light, 0.85 numerical aperture, 143 nm site pitch, 160 nm row pitch, eight shades including blank, and 688/676/688/688 payload bytes per packet. At each pulse count and layer, two public power probes choose new laser commands. Probe noise can differ between counts. Five separate known strips train the reader.
* Each write visit uses the existing nominal 2 ns pulse with 1.25% power, 12.5 ps timing and 3.75 nm placement standard deviations. For each of those mark errors 10% of the variance is shared across visits. Each row also shifts independently on every visit by 5 nm RMS per axis. The first three error draws on a three-visit write equal those on visits one through three of the longer schedules.
* Every strip is read at 3.845 m/s from two offsets, with 4 or 8 reads per offset. The 8-read and 16-read averages share their first eight passes. Each count starts with an empty packet list and a separate fit. The decoder uses the [FFT filter](../rapid_next/fourier.py), tracks shade centres in sampled strip order, and tries up to 32 rounds. No retries or group repairs are included. An independent byte comparison checks every accepted packet and address.
* The bit score is one minus the mean log loss in bits before iterative packet correction, after tracking the shade centres. A higher score means the detector assigned greater probability to the correct bits. The packet count measures how often those bit estimates led to complete, correct packets.

## Scope

The [writer model](../rapid_next/overlay.py) assumes each visit converts a fraction of the coating that earlier exposures left unchanged. An actual blank could behave differently. The 475.21 GB figure describes the space allocated by this layout. It still assumes that calibration holds over 360 payload strips. This screen cannot validate full-disc capacity, material response or long-term reliability.

For the six-pulse control, the generator checks all sampled masks and available read averages against File C, including the training strips. The original reader updated its detector on intervening strips and kept packets across retries. This screen skips the intervening strips and starts each read count fresh, so the two runs can produce different packet decisions on identical masks.

## Reproduction

From the project root, the first command checks the saved records using the standard library. The other two regenerate both CSVs with Python 3.12, the project dependencies, and two worker processes. Keep the reference data in `rapid_next/results/return5` and the existing thermal tables. The simulation uses temporary files inside this directory and deletes each after processing.

```sh
python3 -B screen_next/audit.py
python3 -B screen_next/pulse_count.py
python3 -B screen_next/audit.py --write
```

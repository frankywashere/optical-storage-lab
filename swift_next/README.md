# How fast can we read the 475 GB layout?

**The 32× exposure setting with 64 passes recovered 126 of 144 packets. Running four times faster with the same number of passes recovered 102.** The faster reading missed 24 packets that the slower one recovered. Every success on that faster setting was also readable at the slower setting.

Imagine photographing a page under dim light. You can expose the sensor longer or take many short photographs and average them. Both approaches can collect the same amount of light. The results may differ because each photograph adds a little electronic noise and the reader has to line up the images.

## What the speed changes cost

These are short comparisons on the [475.21 GB layout](../robust_next/README.md). We disabled all repairs across packets to see exactly what the optical reader and the error correction inside each packet could accomplish. The same 98,640 bytes were written in every trial.

| Speed | Passes per row | Packets out of 144 | File bytes | Sample travel | Full layout travel |
|---:|---:|---:|---:|---:|---:|
| 1/32 | 64 | 126 | 86,364 | 23.340 s | 1,323.48 days |
| 1/8 | 64 | 102 | 69,852 | 5.835 s | 330.87 days |
| 1/32 | 8 | 18 | 12,168 | 2.918 s | 165.44 days |

The speed column is a fraction of the original modeled 3.845 m/s. Passes are the total for each row, split evenly between two viewing positions. Sample time counts only 16 strips carrying file packets, with a single spot moving along the 12 central rows in each strip. The last column extrapolates this travel time to every packet strip on the proposed disc, including those carrying group repair data. These are optical scan estimates. Actual mechanics, extra reads and software decoding would take additional time.

Reducing the pass count from 64 to 8 at the slowest speed left only 18 successes, all on the second layer. The reader recovered all 18 of these packets at 64 passes too. Neither faster option contributed a new packet to the best reading. There were no detected timing slips or accepted wrong packets.

The 1/8-speed, 64-pass setting spent twice as much time as the 1/32-speed, eight-pass setting. It also changed the noise in each measurement and the number of measurements averaged. This comparison cannot separate those effects. The full scan times describe visiting every strip even if decoding fails. They do not imply that reading an entire disc would succeed.

[Comparison and times](summary.csv) · [Three matched settings](trials.csv)

## What this test controls

We used the [group decoder](../robust_next/groups.py) with a single calibration choice per strip, the same 21-row filter and iterative packet recovery. Each of four layers has a [24-row optical scene](../aperture_next/band.py). Only the middle 12 rows carry the packets being scored. The pickup has 405 nm light and a numerical aperture of 0.85. It scans each row 25 nm to either side of centre. A random shift of up to 10 nm on each data strip is common to both positions. The reader aligns the two views and estimates shade levels from the observed signals.

* The data come from the [earlier file](../robust_next/results/groups.csv). Each layer uses the seed 11,130,000 plus its model ID, respectively 140, 141, 152 and 255. We use the first 36 file packets of each layer. The payloads are 688, 676, 688 and 688 bytes per packet. Source signatures are verified against the archived file prefixes, and hashes verify identical written optical masks for the five training and four packet strips across the read settings.
* Along each row the spacing is 143 nm. The rows sit 160 nm apart. We kept the original random write precision of 1% peak-power variation, 10 ps pulse-duration variation and 3 nm placement variation per axis. The average write power also rose by 0.5%, 1%, 1.5% and 2% across the four data strips following calibration. The earlier complete-group test spread the same increase over 20 strips, so a direct match to that test's first four optical observations would be inappropriate.
* All 144 packets must match to claim a complete short read without group repair. We checked each accepted packet against its expected address and file content. A missing packet is a known gap. There is no hidden credit for a hypothetical repair. This sample cannot establish full-disc reliability or long-term material behavior.
* The shared seeds keep the written marks fixed. Individual read errors still vary. Slower movement increases the expected detected photons per sample and affects the modeled bandwidth. The random photon counts respond to brightness. Changing the pass count changes the draws used for individual timing errors. The [read model](../paired_next/framed.py) retains a common timing disturbance for corresponding positions.

## Time accounting

One scored strip requires 1,596 × 143 nm of travel along each of 12 rows. Multiply this distance by the pass count and divide by the chosen speed. Multiply again by 16 for the sample or by 54,436 × 360 × 4 for the projected four-layer scan. We assume adjacent strips can share context when scanning a continuous track. If all outer rows have to be scanned independently each time, the required travel increases.

The summary also estimates the isolated test with all 24 rows per scene and the calibration scans. Per layer this includes nine strips at the chosen settings, five known and four unknown, plus two 12-row power probes at the original speed with 32 passes. This second estimate counts every outer row anew. The sample overpays for calibration because it only writes four packet strips after seven calibration strips. The capacity model assumes those seven cover 360 packet strips.

## Reproduce the comparison

Use the first command to verify the saved outputs with the Python standard library. Run the other commands in a separate project copy with the [numerical dependencies](../shape-requirements.txt) to replace the generated CSV files.

```sh
python3 -B swift_next/audit.py
python3 -B swift_next/timed.py
python3 -B swift_next/audit.py build
```

[Main experiment](timed.py) · [Counts, source checks and arithmetic](audit.py)

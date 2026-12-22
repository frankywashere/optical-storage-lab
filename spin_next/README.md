# Does spinning faster shorten a 475 GB read?

The model keeps the same five-pulse write on all four layers of the [previous experiment](../sprint_next/README.md). Data and read noise are synthetic. The 475.21 GB is projected from a single four-layer region. No drive was modified or operated.

## Verified full-file test

**10% faster rotation saved only 2.7% of ideal travel against the fixed scan schedule.** All 8,729,640 bytes matched the earlier 5-pulse file. The reader initially accepted 11,348 of 12,960 packets. Its first software repairs brought that to 11,894. Two additional passes in 235 of the 720 paired areas and further software repair brought it to 12,952. Group parity restored the last eight. All 72 groups passed, with at least one spare repair per group.

| Reader schedule | Projected travel | Return visits per region |
|---|---:|---:|
| Original speed, fixed passes | 6.224 days | 0 |
| 10% faster, selective retries | 6.054 days | 235 |
| Original speed, earlier staged schedule | 5.991 days | 410 |

The 10% speed increase saved 4.08 hours against fixed scans but cost 1.52 hours against the staged schedule. Extra return delays averaging about 1.15 ms per visit would cancel the gain over fixed scans. Real motion delays are unknown. These times exclude software processing. The test did not measure an end-to-end speedup.

[Verified counts](recovery.csv) · [Per-layer results](layers.csv) · [Recovered bytes](full/recovered.bin) · [Earlier schedules](../sprint_next/summary.csv)

At twice the original speed, five timing-estimator variants recovered 30, 0, 3, 3 and 97 of the same 432 packets, versus 42 at the default. Reducing the penalty for timing corrections from 0.012 to 0.003 gave the best result. That setting has not been validated on independent data. No complete file was tested at twice speed.

## Initial packet recovery on the same 432 packets

| Linear speed | Passes by layer | Ideal travel without retries | Verified packets before group repair |
|---|---|---:|---:|
| 1× | 10, 6, 12, 10 | 149.39 hours | 396 |
| 1.10× | Same | 135.81 hours | 342 |
| 1.25× | Same | 119.51 hours | 299 |
| 1.50× | Same | 99.59 hours | 210 |
| 2× | Same | 74.69 hours | 42 |
| 4× | Same | 37.35 hours | 0 |
| 4× | 6 on each layer | 23.59 hours | 0 |
| 2× | 20 on each layer | 157.25 hours | 393 |

Repeating scans at twice the speed recovered almost as many packets as the baseline, but consumed more travel time. At 2× speed and the original pass counts, removing sampling jitter and interpolation losses raised the score to 387. At 4× and six passes, even ideal sampling yielded zero. The modeled 24-hour schedule gives the detector roughly 16% of the original total light per average site.

In separate sensitivity tests doubling both speed and optical power yielded 380 packets. Even seven times the modeled optical power and four times the receiver bandwidth at the one-day setting yielded only 357. These numbers offer no assurance of a readable file or a safe operating point for a real disc.

The [previous software benchmark](../sprint_next/timing.csv) measured 56.33 seconds per 8.73 MB region under the fixed scan schedule. To process 54,436 regions in a day would require 1.59 seconds per region including all retries, about 35.5 times the previous measured throughput. Faster motion does not address that cost. Sensor synthesis time in this experiment is excluded from these comparisons.

## What changed

We varied **linear speed under the laser** relative to 3.845 m/s. At a particular radius, twice the rotation rate gives twice the linear speed. The single spot still collects light from four samples per site per pass at the same two lateral offsets. At double speed each sample gets half the time and half the expected photoelectrons. This is like shortening a camera exposure. It also pushes signal frequencies higher in the model's 95 MHz receiver.

The sweep adjusts the frequency response of each previously rendered view by the ratio of the new and old filter gains, then generates photon counts at the new exposure. Detector noise per sample stays fixed. The digitizer is assumed to keep up. The clock offsets and drift remain fixed in spatial units. Higher vibration, spindle constraints, reduced laser stability, real tracking limitations and coating damage are outside the model. The higher-light cases are sensitivity checks. They have no validated hardware or medium specifications.

## How to read the data

[Comparison](comparison.csv) reports the first decoder attempt on the same 432 packets per setting, sampled from the beginning through the end of the test region. Each of six paired areas per layer carries 18 packets. Five known training patterns per layer are also read at each setting. The reader checks addresses and checksums, then an independent comparison checks every accepted byte against the generated original. The sweep does not include cross-packet repair. Projected hours assume zero retries, even for failed settings. These are travel costs of attempted scans.

* The standard pass counts are 10, 6, 12 and 10 on layers 0 to 3. The day setting uses six per layer at four times speed. The equal setting gives every layer 20 passes at twice speed, slightly more total travel than the standard setting.
* The power and bandwidth columns are ratios to the baseline. All ordinary runs retain the existing read power and bandwidth. The wide case raises bandwidth along with speed. The model assumes the same electronic noise even with this increase.
* The locked cases remove sampling jitter and alignment errors, while keeping the lateral tracking offsets of the original optical views. They sample independent photon noise and electronic noise at the correct locations. This diagnostic also removes interpolation losses. It is an optimistic comparison, not an algorithm or an upper bound for every reader.
* [Clock trials](clock.csv) rerun the same noisy 2× measurements. A longer fitting window lets more samples influence each estimate of the timing error. A larger regularization number discourages large corrections. All these runs use the real estimator and have no access to true timing. The reference uses 384 samples and 0.012. Selecting a setting on these same 432 packets gives no independent confirmation of its performance.

## Reproduction

Use the same project dependencies and Apple Metal environment as the four-layer reader. Run in a separate working copy. If the cached five-pulse writes are missing, first run `python3 -B region_next/blocks.py full 5 4 180`. The code reuses exactly the same five-pulse payload, write offsets and 25% higher random write scatter. Regenerate in this order from the project directory.

```sh
python3 -B spin_next/test_speed.py
python3 -B spin_next/test_speed.py extra
python3 -B spin_next/adjust_clock.py
python3 -B spin_next/region.py
python3 -B spin_next/report.py
```

The [full-region test](region.py) feeds fresh simulated observations to the same [decoder](../sprint_next/reuse.py) through an optional input function. It accumulates each additional pass once, using the same noisy observations up to that point. The source is used only after reconstruction to check the result. [Report code](report.py) regenerates the reference and checks packet states, scheduled revisits and group repairs. Measured runtime for generating synthetic signals is excluded from projected optical travel.

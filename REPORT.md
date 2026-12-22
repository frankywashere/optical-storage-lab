# Research handoff | Four-layer optical storage

## Decision

Keep five write pulses per nonblank mark as the reference. Use the original scan speed with 10, 6, 12 and 10 passes on layers 0 through 3 as the control. **Improving how the reader estimates timing and how quickly it processes samples is more promising than increasing rotation alone.** The 24-hour target failed the first packet screen at the original read power.

This is a software investigation. No laser was fired, no physical disc was written and no drive firmware was tested. The 128 GB BDXL blank is the proposed starting medium. A stock reader cannot be assumed to expose the optical data this code requires.

## How the proposed recording works

The model places possible marks every 143 nm along a track, with staggered rows 160 nm apart on both the groove and the land. It assumes eight distinguishable brightness levels including blank. Each site therefore carries three coded bits. Several weaker 2 ns exposures separated by cooling build a shade. A reader looks at two lateral offsets and estimates how the light from neighbouring marks overlaps. It revises uncertain bits using packet checks and uses three repair packets per group for remaining gaps.

The stress test increases random write error standard deviations by 25%, giving 1.25% power variation, 12.5 ps timing variation and 3.75 nm positioning variation per axis. Ten percent of the variance repeats across exposures. The model also adds 5 nm row movement per pass, a 2% power ramp and up to 10 nm lateral read offset. These are assumptions, not measurements from a purchased blank.

One region per layer gives 72 groups of 177 data packets and three repair packets each. The four payload sizes are 688, 676, 688 and 688 bytes. The accounting includes calibration, training and coding overhead. Fitting 54,436 sets of regions in the modeled annulus gives 475,206,683,040 bytes. One file tests only 0.00184% of that layout. Separate training neighbours would reduce the projection to 468.83 GB. Defect reserves and filesystem space could reduce it further.

## What succeeded

Each row below recovered the same 8,729,640 bytes. Times project ideal single-spot travel with calibration, excluding seeks and computation. The repeated trials are comparisons on one payload, not independent evidence of an archive failure rate.

| Write pulses | Read policy | Scan days | Return visits per 720 areas |
|---:|---|---:|---:|
| 3 | 64 passes per row | 41.93 | 0 |
| 4 | Earlier first-scan recovery with software repair | 14.09 | 0 |
| 5 | Two extra passes where needed | 5.99 | 410 |
| 5 | Fixed number per layer | 6.22 | 0 |
| 5 | 10% faster, selective retries | 6.05 | 235 |

[Three- and five-pulse comparisons](sprint_next/summary.csv) · [Four-pulse trial, row range4-1](region_next/results/summary.csv) · [Faster rotation by layer](spin_next/layers.csv)

Three is the lowest successful count tested on this file. Two failed on an earlier smaller file with the noisy reader. The 10% faster trial saved about four hours of travel versus the fixed control. It lost about 1.5 hours versus the earlier staged policy. A return delay of about 1.15 ms per revisited area would erase the advantage over the fixed control. Real drives may combine nearby revisits.

At 1.10× the decoder initially accepted 11,348 of 12,960 packets. Software raised this to 11,894. Selective rereads and further decoding reached 12,952. Group repair supplied the final eight. No group needed more than two of its three repair packets. The recovered file SHA-256 is `801b81eebcbbe670cd0e0c7c0854dd165b3fb63dbc725aaf845be1d4e8cde7ba`.

## What limits speed

At the same power, doubling speed approximately halves the photons per pass. The model also accounts for the 95 MHz receiver response. On the same 432 packets, the original first pass recovered 396, double speed recovered 42 and quadruple speed recovered zero. At double speed, 20 passes per layer restored 393, but took more modeled travel than the control. The one-day setting of four times speed and six passes recovered zero even with ideal sampling. [All 21 conditions](spin_next/comparison.csv)

The useful clue is the gap between **97 and 387** at double speed. Changing the timing penalty from 0.012 to 0.003 raised recovery from 42 to 97. The idealized reader recovered 387 with sampling jitter and interpolation losses removed. That comparison also changes the noise realization. It does not establish that timing software alone can reach 387. The 97-packet setting was chosen on the test sample and needs a holdout.

Processing is still slower than scanning. On the same fixed observations, CPU replay took 64.89 seconds and the M5 hybrid took 56.33 seconds. A concurrent hybrid run took 81.76 seconds. These single timings begin with aligned, averaged observations. The 56.33-second run projects to 35.49 days if repeated unchanged. Keeping up with the 6.22-day scan needs about 9.88 seconds per region, 5.7 times faster. Processing and scanning could overlap. [Timing data](sprint_next/timing.csv)

## Next experiments, in order

1. **Test timing on unseen data.** Start in [adjust_clock.py](spin_next/adjust_clock.py). Freeze the 384-sample window and both penalties before scoring. Reserve strip pairs outside 0, 35, 71, 107, 143 and 179. Compare identical noisy samples, log per-layer misses and include a second independent write seed. Change both generator and independent scorer seed definitions together. Keep training pilots separate. Treat the perfect-timing run only as a diagnostic.
2. **Separate clock error from interpolation loss.** Use identical photon draws for the comparison wherever possible. Compare estimated offsets, known offsets with the same interpolation and direct sampling at the target points. Test a smoother trajectory fit across adjacent windows. Keep 1× and 2× controls. Promote a candidate only after byte-exact full-region recovery with retries charged.
3. **Reduce processing time.** Profile [reuse.py](sprint_next/reuse.py) and [Metal batching](sprint_next/metal_batch.py). Reuse fitting work across regions where drift permits, keep batch buffers resident and measure transfer time separately. Compare at least three alternating CPU and hybrid runs on identical saved inputs. Report median and spread, every wrong acceptance, time through reconstructed bytes and remaining repair margin.
4. **Challenge the recording assumptions.** Test stronger correlated drift, cross-layer reflections, continuous boundaries and irreversible saturation after the first pulse. Record where recovery fails. Before buying a drive, establish access to raw reflected signals, independent pulse control and a way to measure whether eight shades survive repeated exposure on land and groove. No available measurement in this project establishes those properties.
5. **Revisit economics only after validation.** The original objective was inexpensive storage in Canada. At a historical C$29 per blank, 475.21 GB would cost about C$61/TB for media alone. This is an illustrative calculation, not a current price check. Compare against new large drives at procurement time and include hardware, failed burns and energy.

## Where to start in the code

| Task | Entry points |
|---|---|
| Generate optical views | [blocks.py](region_next/blocks.py), [exposure model](rapid_next/overlay.py), [coating candidates](calib_results/survivors.json) |
| Simulate read noise | [sensor.py](synth_next/sensor.py), [speed sweep](spin_next/test_speed.py) |
| Fit and decode | [area_rx.py](region_next/area_rx.py), [strip decoder](quick_next/fast_strip.py), [CPU correction](kernel_next/predict.py) |
| Accelerate error checks | [Metal shader](metal_next/layered.metal), [bridge](metal_next/bridge.m) |
| Replay and audit | [full run](spin_next/region.py), [independent checks](sprint_next/audit.py), [summary builder](spin_next/report.py) |

For each new result, preserve seed, configuration, machine, raw counts, attempted passes and failures. Distinguish a packet screen from a recovered file and both from physical media. See the [setup guide](README.md) for the clean-checkout workflow.

# A faster strip decoder for the 475.21 GB simulation

**The warmed strip decoder ran 3.67 times as fast as the previous FFT decoder** on 160 matched strips. The new decoder recovered both 484,980-byte files, including two packets repaired on the second file.

| Saved file | FFT time | New time | FFT packets | New packets |
|---|---:|---:|---:|---:|
| A, lean | 24.645 s | 6.750 s | 720/720 | 720/720 |
| B, verify | 44.693 s | 12.123 s | 714/720 | 718/720 |

Before group repair, the accepted packets differed on one strip. On file B, layer 2, strip 16, the FFT version missed six packets, exceeding the three-packet repair limit. The new one missed two and recovered both through repair. The earlier [non-FFT reader](../rapid_next/results/verify/log2.csv) missed three. Treat that difference as numerical sensitivity at the edge of decoding. This small sample cannot establish better reliability. Both timed methods chose the same shifts and iteration counts throughout.

The first benchmark stopped on that six-packet shortfall. I retained the first six completed layers, changed the scorer to record a failed group, and timed the last two layers again without changing either decoder.

These are timings for the software step that reads a strip of nine packets. The projection of capacity, the optical measurements, number of reads and laser travel are unchanged. No physical hardware was tested.

## What changed

The previous [FFT reader](../rapid_next/fourier.py) already measured neighbouring marks together. This version avoids building the same large intermediate tables as it tries different positions of the laser over a row. The reader works directly with the samples that the filter actually uses. Once it finds the best position, it keeps that result when it adjusts the eight shade estimates.

During error correction, the reader repeatedly turns estimates of one bit's strength into clues about other bits. [The new code](fast_strip.py) speeds up the most expensive logarithm by interpolating between stored values, using fine spacing near zero. It also computes the odds for the eight shades in compiled loops. The reader retains the same 31 possible offsets, six shade adjustments, neighbouring-mark predictor, check schedule, address checks and CRC. Approximate arithmetic and a different order of operations can change a borderline decision.

The [numerical check](numerics.csv) found a maximum absolute difference of 5.70 × 10⁻¹² or less over 1,000,001 samples of the interpolated function. In six strips, standardized readings differed by at most 9.6 × 10⁻¹⁴. A separate retry kept four accepted packets intact and recovered the other five.

## How the timing was measured

The [benchmark](benchmark.py) reused each saved eight-pass optical average and the known pilot strips from [rapid_next](../rapid_next/README.md). It fits the original detector with the same 21-row training geometry, then warms up both implementations. Each timed pair processes the same retimed strip, alternating which decoder goes first. Each uses a limit of 32 rounds with no prior packets. Each file contains 20 strips per layer on four layers. The original file is opened for comparison only after both methods have finished decoding a layer. Every accepted packet is checked against the original, including its address. When at most three packets are missing, standard group repair must reproduce the layer byte for byte. A larger shortfall is counted as a failed group. This benchmark does not give either method a second read.

The timings sum one run per strip on one worker while other tasks were running on the machine. The [raw timings](benchmark.csv) and [summary](summary.csv) cover the strip calls alone. They exclude loading, pilot fitting, retiming, compilation, outer repair and scoring. They cannot be compared directly with the earlier four-worker end-to-end process timings, or used as a forecast of full-disc speed.

## Use or repeat

From a process with `rapid_next` and `quick_next` on the Python import path, import `rapid_protocol` first to resolve the existing simulator modules. Then use the same arguments and return convention.

```python
import rapid_protocol
from fast_strip import inspect_strip

packets, shift_nm, rounds_used = inspect_strip(d, model, predict, j, v, old, rounds)
```

Use a fresh fitted detector for each calibration. The callable caches the filter on the detector object. It expects the existing 24-row, two-view frame, taps `(10, 40, 28)`, a 6,120-bit codeword and a list of nine previously accepted packets or `None` entries.

To recount the stored results, run `python3 -B quick_next/audit.py` from the project root. This checks the timing records and numerical error bounds. To regenerate the measurements and recheck the recovered bytes, use the [project dependencies](../shape-requirements.txt) and the saved `lean` and `verify` data.

```sh
python3 -B quick_next/benchmark.py
python3 -B quick_next/test_local.py
python3 -B quick_next/audit.py write
```

The commands overwrite the local CSV measurements. `python3 -B quick_next/speed.py` separately profiles five strips from the older FFT decoder.

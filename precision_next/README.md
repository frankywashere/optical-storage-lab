# Recovering more from imperfect marks

**On a fresh four-layer simulation, the reader recovered 129 of 144 packets after the change, up from 53 on the same scans.** The improved decoder left 15 missing packets before group repair. This small test shows increased tolerance to laser errors. It cannot establish that a disc written under those conditions would be readable.

Imagine trying to read a blurred line of type. Each letter leaves a little ink around the letters next to it. If we can tell what some nearby letters were, we have clues about which smudges to ignore. Our new reader learns how much nearby marks affect each other from the five known strips already recorded for training. It does more calculations on the same light readings.

## The comparison

We kept the [400.22 GB layout](../capacity_next/README.md). Under the usual simulated control, independent fluctuations have standard deviations of 1% in peak power, 10 ps in pulse duration, and 3 nm along each placement axis. Here all three were **25% larger** throughout calibration and recording. That is 1.25%, 12.5 ps and 3.75 nm respectively. These are random errors on individual marks. [Changes in average power](../refresh_next/README.md) are a separate problem.

| Original packets matched | Initial test | Fresh test |
|---|---:|---:|
| [Existing combined reader](../read_next/hybrid.py) | 34 / 72 | 53 / 144 |
| Earlier neighbour predictor, up to 15 more updates | 51 / 72 | 81 / 144 |
| Expanded predictor, up to 7 more updates | 58 / 72 | 99 / 144 |
| Expanded predictor, up to 15 more updates | **69 / 72** | **129 / 144** |

All four methods used identical observations within each comparison. The fresh trial used different source bytes, calibration draws, placement errors, tracking offsets and scan noise. Additional updates use no extra scans. The comparison at 15 updates shows a gain of 48 fresh packets over giving the old predictor the same number of chances. We observed no accepted packet with wrong contents.

| Layer | Bytes per packet | Existing reader | Expanded, up to 15 updates |
|---|---:|---:|---:|
| 0 | 632 | 8 / 36 | 30 / 36 |
| 1 | 636 | 21 / 36 | 33 / 36 |
| 2 | 616 | 21 / 36 | 36 / 36 |
| 3 | 616 | 3 / 36 | 30 / 36 |

In the fresh trial 80,604 of 90,000 user bytes were in exact packets. Only the first four strips on each layer were tested, so these counts exclude the outer repair code, which needs a complete region. The direct miss rate is far higher than the 3/180 repair budget. More full-region testing with additional reads would be required.

[Results by layer](summary.csv) · [Initial observations](pilot.csv) · [Initial control](pilot_control.csv) · [Initial short retry](pilot_retry.csv) · [Initial long retry](pilot_long.csv) · [Fresh observations](fresh.csv) · [Fresh control](fresh_control.csv) · [Fresh short retry](fresh_retry.csv) · [Fresh long retry](fresh_long.csv)

## What changed in the reader

We retained the staggered 155 nm spacing, 14-site markers, 70% contrast target and 64 passes, split evenly between offsets of −25 and +25 nm. Each data strip had a new random lateral displacement within ±10 nm common to both views. The decoder estimates the shift using the original reader. The simulator's true offset and coating parameters do not enter the retry. The four coating responses are 140, 141, 152 and 255 in layer order.

The earlier predictor considered the mismatch between measured and expected brightness around a mark. The new predictor uses up to 28 nearby marks. For each, it estimates three quantities using the possible shades and their probabilities.

* The mismatch in units of the expected noise for that shade.
* How far the shade lies above or below the middle.
* How far the shade lies from the middle in either direction, squared and centred.

The last two training strips fit separate coefficients for the groove and the land. As a packet passes the checks, it tells the decoder exactly which neighbouring shades to expect. For remaining packets the decoder uses probability estimates from the error-correction algorithm. The expanded predictor also changes the uncertainty estimate and models the simulator's periodic boundaries. An edge row sees the opposite edge as its next neighbour, just as in the simulated optics. On hardware the reader would need observations of actual adjacent rows. These changes were tested together.

The algorithm preserves all previously accepted packets and uses the known format's size and address. It checks the packet checksum, size and expected local address. The simulator compares accepted bytes with source bytes to score each test. The source data are kept separate from decoder inputs.

### Could a slightly different alignment recover the last packets?

On the five strips with gaps after 15 updates, we retried the same readings at −2, +2, −4 and +4 nm relative to the original offset estimate. We retained every accepted packet between attempts. [None of these shifts added a packet](shifts.csv). This leaves the errors unresolved on the original observations.

## Replay and reproduce

The [saved readings](reading.npz) contain five public calibration patterns, their observations and the two views of the first fresh strip on layer 0. The existing reader got six packets on this strip. The expanded reader filled all three gaps, recovering **5,688 user bytes**. The replay's decode command works with the source file removed. The check command compares the decoded bytes with [the separate reference](reference.bin). This example covers one strip.

Run from the project root with the existing [numerical dependencies](../shape-requirements.txt). The [audit](audit.py) uses the standard library.

```sh
python3 -B precision_next/audit.py
python3 -B precision_next/replay_precision.py check
python3 -B precision_next/replay_precision.py decode precision_next/reading.npz recovered.bin
```

To regenerate the trials in a fresh extracted copy, run the [simulator](observations.py), [software retries](precision.py), [local shift check](shifts.py) and [replay tool](replay_precision.py). This generates temporary thermal tables and intermediate observations.

```sh
cd precision_next
for test in pilot fresh
do
  python3 -B observations.py "$test"
  for mode in control retry long
  do
    python3 -B precision.py "$test" "$mode"
  done
done
python3 -B shifts.py
python3 -B replay_precision.py record
python3 -B replay_precision.py check
python3 -B audit.py save
```

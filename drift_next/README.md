# Can we subtract another layer's reflection?

Imagine reading two pages on thin paper. A little of the printing on the back shows through the front. If you also scan the back, you may be able to estimate how much of it shows through, line the images up and subtract the unwanted printing. This experiment tries that on the **356.52 GB split-spacing simulation** using the four layers already in the design.

The result is about resistance to interference. It adds no recording space. All reflections in this study were added in software. The 10% example is a chosen test signal, **not a measurement of a BDXL disc**.

**The original 4,320-packet replay failed completely when we added a stable 10% echo.** Estimating and subtracting it from the same observations recovered all 4,320 packets and all 36 groups. That is 2,531,808 bytes of user data, checked against the originals. Estimated gains ranged from 10.17% to 10.23%. The long test reuses the original archive, including the first five strips used for the smaller comparison below.

This case is favourable to subtraction. The simulated echo includes the actual noise already present on the partner trace. An actual second scan would introduce independent noise, and the leakage might follow a different pattern. We would need access to both registered layer signals and enough memory to process them together.

## How much interference can it tolerate?

Each entry counts exact original packets on four simulated layer responses summed together. Both readers see the same affected scans. The ordinary reader already learns from five local test patterns and uses neighbouring marks to retry difficult packets. The new method adds a step that uses the other layer's scan and its known calibration pattern.

| Added echo of the other layer | Initial test, ordinary | Initial test, subtraction | Fresh test, ordinary | Fresh test, subtraction |
|---|---:|---:|---:|---:|
| None | 180/180 | 180/180 | 288/288 | 288/288 |
| 1% | 180/180 | 180/180 | — | — |
| 2.5% | 180/180 | 180/180 | — | — |
| 5% | 168/180 | 180/180 | 270/288 | 288/288 |
| 10% | 0/180 | 180/180 | 0/288 | 288/288 |
| 20% | 0/180 | 180/180 | 0/288 | 288/288 |

These tests use a sharply defined echo with a fixed shift. A blurred echo at the same multiplier caused fewer losses. For example, at 10% with a Gaussian blur of one mark spacing along the row, the ordinary decoder recovered 149/180 and then 241/288 on fresh observations. Subtraction recovered all in both samples. Further blurring suppressed even more high-frequency detail, making the echo easier for the ordinary decoder to ignore.

[All results](summary.csv) · [Initial sample](screen.csv) · [Fresh simulated recordings](fresh.csv) · [Longer test](long.csv)

## What the model adds

We start with the prior [four-layer recording](../adaptive_next/README.md). Layers 0 and 1 have 155 nm between centres and are treated as a pair. Layers 2 and 3 use 160 nm and form the second pair. Each strip has 12 rows. Each row has four aligned samples per mark position. Both designs use the same simulated 405 nm reader, 32 scans, eight brightness grades and 596 user bytes per packet. The receiver is given this packet size and the paired layer numbers. Discovering the packet size and locating the region on the disc are outside this test.

For each member of a pair, add a fraction of the other layer's varying signal, after subtracting the other layer's average brightness over its five calibration strips. For a sharp 10% echo this adds 0.1 times the other trace's deviation from that mean. It is a multiplier on registered signal values, not a percentage of incident laser power or a probability of erroneous bits. Some variants first blur that trace along the row. Shifting and blurring use periodic strip edges.

The 180-packet test uses the first five data strips from each archived recording. We shift echoes in opposite directions by five samples. For the 288-packet test we simulate eight fresh strips per layer with new calibration patterns, data and optical noise. We reverse the directions and use an eight-sample shift. The four coating models remain 140, 141, 152 and 255. The same test observations are reused across echo strengths. Do not add those counts as independent trials.

## How the reader estimates the echo

1. Each layer has five known calibration strips already included in the earlier space calculation. We correlate their known random brightness labels with the recorded signal of that layer and with the recording of its partner. The common timing markers and 12 nearby positions on each side are excluded from the labels.
2. The pattern from a different layer should be weak in the target scan. Compare how strongly the partner pattern appears in both scans. Fit the amount, delay and blur in each direction. The reader searches delays from −14 to +14 samples, Gaussian blur widths of 0, 2, 4 and 8 samples and gains between 0 and 0.5. These ranges are assumptions. No additional test marks were written.
3. Estimate each layer's true signal by subtracting the fitted echo from the original observation of that layer. Repeat four times, using the latest corrected estimates of the partner. The reader trains on the corrected calibration strips and runs the [joint decoder](../joint_next/README.md) on the corrected payload. The fitting and decoding routines receive no hidden echo settings or original file bytes. We score the recovered bytes afterward.

The result assumes that the unwanted signal is a filtered version of a partner trace we can actually read. It will be less useful for effects uncorrelated with that trace. We add interference **after** timing alignment and averaging, so this test cannot reveal interference that prevents initial alignment, alters shot noise or changes the writer's choice of power. It also omits phase-sensitive optical interference, the different pitches across the middle layer boundary, changing sideways tracking within a row and multiple neighbours at once. These are reasons to keep the result conditional.

## What if the reflection moves?

A separate check varies the time delay of a sharp 10% echo between strips. The echo stays fixed through the calibration patterns. Over the data it shifts an additional amount, rounded to the nearest sample, following a cosine with a seven-strip period. We apply the same extra shift in both directions. This is a change **along the row** in the unwanted signal's delay. It does not model the laser moving sideways across tracks.

A fixed subtraction becomes inaccurate. In the fresh eight-strip test an echo drifting by up to two samples reduced the corrected count to 218 of 288. We tried a second method on the initial five data strips. For each strip, the receiver tries nine possible corrections to the calibrated delay, from −4 to +4 samples. It prefers the adjustment that makes the measured shades most consistent with its training patterns. It recalculates each target separately, using the other layer's first corrected scan. Only the best-scoring adjustment goes through the packet decoder. [Delay estimates and packet counts](follow.csv)

| Largest change after calibration | Fixed estimate | Per-strip estimate |
|---|---:|---:|
| No change | 180/180 | 180/180 |
| Quarter of the mark spacing | 180/180 | 180/180 |
| Half of the mark spacing | 123/180 | 180/180 |
| Full mark spacing | 57/180 | 180/180 |

These results use the same five strips per layer as the initial screen. The simulated changes fall on exact sample boundaries inside the search range. Fractional shifts, a moving blur and different shifts within one strip remain open. The fresh recording and full-group replay used the fixed estimate. The more flexible method has only had a short test.

## Repeat the experiment

Run in a separate copy with Python 3.12 and the [numerical packages](../shape-requirements.txt). The audit uses only the standard library. Regenerating fresh observations uses the shared thermal tables, built if missing. Other trials use the saved recordings in adaptive_next/results/record. The simulation commands replace local result files. Two worker processes run per simulation command.

```sh
cd drift_next
python3 -B leakage.py screen
python3 -B leakage.py fresh
python3 -B leakage.py long
python3 -B follow.py
python3 -B audit.py
```

[Simulation and subtraction](leakage.py) · [Per-strip adjustment](follow.py) · [Count and group checks](audit.py)

# Reading neighbouring BDXL marks together

The experiment changes the software that interprets a scan. The disc layout, calibration, recorded marks, laser settings, motion errors and optical samples stay fixed between the two readers. The second reader can retry rejected packets up to three times using the same observations. It makes no additional scans.

Imagine blurry dots drawn on graph paper. If you can work out what the neighbouring dots should have looked like, the difference between those dots and their blurry measurements gives you a clue about the dot in the middle. Marks from three packets alternate along each row, so a packet that is already readable helps the packets beside it.

## Matched comparisons

Every count below is an exact packet match before any recovery across packets. The earlier reader is the first pass of the new reader. A checksum alone does not count as a match. Both outputs are compared with the original bytes.

| Conditions | Spacing | User bytes per packet | Earlier reader | Joint reader |
|---|---:|---:|---:|---:|
| Nominal, previous sample | 155 nm | 596 | 24/144 | 140/144 |
| Nominal, previous sample | 160 nm | 596 | 131/144 | 144/144 |
| Nominal, previous sample | 165 nm | 596 | 144/144 | 144/144 |
| Tougher writing, previous sample | 160 nm | 456 | 137/144 | 141/144 |
| Tougher writing, previous sample | 170 nm | 456 | 144/144 | 144/144 |
| Nominal, fresh sample | 155 nm | 596 | 48/288 | 286/288 |
| Nominal, fresh sample | 160 nm | 596 | 269/288 | 288/288 |

[Previous sample](boundary.csv) · [Fresh sample](check.csv) · [Longer trial with recovery packets](protected.csv)

The [120-strip test](protected.py) records and recovers one complete block on each of the four simulated layer responses at **160 nm** with 596 user bytes per packet. It uses fresh payloads and scans. Nine packet positions per strip create nine groups on each layer, for 36 groups in total. Each group contains 118 user packets and two recovery packets sent through the same optical channel. Any two missing packets within one group can be restored.

| Reader | Direct matches out of 4,320 | Complete groups out of 36 | Bytes in complete groups |
|---|---:|---:|---:|
| Earlier reader | 3,965 | 18 | 1,265,904 |
| Joint reader | 4,320 | 36 | 2,531,808 |

The earlier reader missed 9, 0, 256 and 90 packets in the respective layer simulations. The new reader recovered all 355 from the same observations, before group recovery. Neither reader returned a wrong accepted packet or a wrong reconstructed group in these tests. Two layers account for almost all of the earlier reader's losses. That variation is a reason to test additional calibrations and layer responses before counting on the projected increase.

This layout projects to **350.86 GB** after reserving room for recovery on a theoretical four-layer disc. The corresponding [165 nm design](../DENSITY_NEXT.md) projects to 340.23 GB, so the smaller gap would save about 3% in area per site and add 10.63 GB of user space. The 155 nm layout would offer 362.18 GB with the same reserve. Both short runs lost packets at that spacing, and the group code was only exercised at 160 nm here.

The short trials use four model responses, one per layer, with a separate calibration for each. Each response contributes four strips of nine packets on the previous sample and eight strips on the fresh sample. The seeds change between experiments. Different pitches in the same short experiment use the same seeds so observations across pitches are correlated. These tests give no estimate of lifetime or full-disc reliability.

## What changed in the reader

1. Use the standard calibrated reader in [framed.py](../paired_next/framed.py). The two power-calibration strips and five reader-training strips are the same for both readers. The first three training strips fit the previous equalizer. The last two supply measurements for the eight levels on each row type.
2. On the last two training strips, calculate how far each measured level sits above or below its expected brightness, divided by the measured spread for that row type and level. Fit a small linear regression separately for groove and land using 14 other positions around each mark. The even and odd rows have the correct half-slot offset. Missing neighbours, markers and guard positions contribute zero. The fit uses a ridge penalty of 0.03 after averaging the cross products.
3. Start with the old decoder. For a packet that passes parity, length and CRC checks, re-encode the decoder's own bytes to infer its symbols. For packets that fail, retain the probabilities of all eight candidate levels. Six iterations of the packet parity decoder supply additional hints. Subtract its input messages, clip the result to ±6, and weight it by 0.8.
4. Use the probable errors of neighbouring marks to predict a local correction. Estimate the remaining variance from uncertainty in those neighbours. The approximation clips the variance multiplier to 0.30–1.25. Recompute the eight likelihoods, turn them into bit probabilities and retry rejected packets. Rounds two and three retain 30% of the preceding optical log-likelihoods for stability.

This is an approximate joint detector. Feedback can circulate, so the estimated likelihoods are not independent. A false checksum acceptance could also mislead later retries. The test counts wrong accepted packets and incorrect recovered groups separately. The CSV field `pilot_variance_fraction` is the average fitted covariance dot product on training data. It is a diagnostic and does not measure the fraction of errors corrected on new packets.

The decoder receives five signal and label pairs, a packet size and the aligned measurement for each unknown strip. It has no input for simulated coating, random seed, true timing, actual written powers or original packet contents. The short trials store the score key separately from the signals and open the key only after both readers return all their answers. In the longer test the simulator generates the data sent through the channel. Only the scoring and reconstruction steps see the original payloads after decoding.

## Capacity and limits

The [interleaved channel](../DENSITY_NEXT.md) assumes four recording layers, 405 nm optics, groove and land rows spaced 160 nm apart, one blank and seven choices of power for a 2 ns pulse. Data marks on alternating rows shift by half a site. The nominal model uses 1% power scatter, 10 ps timing scatter in the write pulse, 3 nm position scatter per axis and 32 scans. The tougher model doubles these three errors, adds 3 nm displacement per row, reduces land heating by 10%, adds 30° reflection phase on lands and uses 16 scans.

A strip covers 12 rows of 1,620 sites including guard sites and timing patterns. Each strip carries nine packets. Each 765-byte coded packet includes a 4-byte address, 4-byte length and 4-byte checksum. The nominal profile also allocates 157 bytes to packet correction, leaving 596 user bytes. The tougher profile allocates 297 bytes, leaving 456. The simulator assumes full areas from radius 24 to 58 mm and rounds down to complete sets of 127 strips per layer. Each set uses seven strips for calibration and training plus 120 for data. The short-trial CSV column `gb` counts all 120. The longer trial uses 118 payload strips and two strips of erasure parity. Its `protected_gb` includes this reserve.

These are decimal GB extrapolated from small simulated regions. Individual layers are simulated separately. The channel assumes that eight brightness states can be produced on ordinary groove and land positions and that drive electronics can deliver raw signals and precise write pulses. It omits reflections between layers, long-term fading, scratches, spares and filesystem overhead. The comparison uses one thermal grid, the standard aligned reader and no imposed constant sideways read displacement. It cannot establish that real BDXL media support the proposed format.

## Reproduction

Use Python 3.12 with the parent directory and its listed dependencies. The audit reads CSVs only. For regenerated runs, use a separate working copy because scripts replace their own CSVs. Calculations use up to two workers per command. The command preparing thermal tables adds missing cache files under `paired/results/cache`. Intermediate aligned scans and separate scoring keys are regenerated in `joint_next/scratch`.

```sh
cd joint_next
python3 -B audit.py

python3 -m pip install -r ../shape-requirements.txt
python3 -B -c 'import capture, thermal; [thermal.build((m,8)) for m in (140,141,152,255,275,269,264,256)]'
python3 -B capture.py boundary
python3 -B experiment.py boundary
python3 -B capture.py check
python3 -B experiment.py check
python3 -B protected.py
python3 -B audit.py
```

The audit checks the archived prior first-pass bit error rates and exact packet counts, independent capacity arithmetic, packet and group counts, missed-packet positions, and byte totals. During the simulation the first strip of each condition also has its bit likelihoods checked against the previous reader to absolute and relative tolerance of 1e-12. Small differences across numerical libraries can affect borderline decisions.

# Can the writer counteract blur near 456 GB?

**The earlier trick of dimming the laser near dark marks failed on the denser layout.** The previous 3.5% rule cut recovery from 27 to 13 of 144 packets. Stronger reductions of 9% and 16% each gave 0 of 144. Reversing the direction gave 21 of 144, a small improvement on layer 2 alone. The original writer had the best total. No setting recovered the full sample.

Imagine the printer softens every letter. One idea is to make dark characters next to white spaces darker still and reduce the ink when dark strokes run together. That adjustment helped in [the earlier 155 nm experiment](../pulse_next/README.md). The tighter design has less room for error correction, and the reader already considers many surrounding marks. We checked whether the adjustment still helps.

## Matched recordings

We reused the [455.79 GB test](../aperture_next/strongest.py) and its [original result](../aperture_next/results/strongest.csv). The [writer](controller.py) made fresh optical recordings for each alternative. Every alternative used the same random file, mark locations, training labels, standardized write-error draws, timing seeds, lateral displacements and read-noise seeds as the original. Different reflected intensities can change the individual photon draws.

Each row below covers four strips on each layer and 36 packets per layer. The test scored each packet by exact agreement with the transmitted bytes after the reader's own retries. No additional optical passes or repairs between packets were used.

| Write adjustment | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Total of 144 |
|---|---:|---:|---:|---:|---:|
| Original 70% cap | 0 | 12 | 6 | 9 | 27 |
| 9% reduction near dark marks | 0 | 0 | 0 | 0 | 0 |
| 16% reduction near dark marks | 0 | 0 | 0 | 0 | 0 |
| 53% cap, no neighbour change | 0 | 0 | 0 | 0 | 0 |
| 3.5% reduction near dark marks | 0 | 6 | 3 | 4 | 13 |
| 2.5% increase near dark marks | 0 | 9 | 9 | 3 | 21 |

[Stronger adjustments](sweep.csv) · [Fainter marks and smaller correction](follow.csv) · [Reverse direction](reverse.csv) · [Summary and verified user bytes](summary.csv)

At the standard 70% contrast setting, a marked cell's laser command is multiplied by one minus the adjustment times the average shade of its six closest neighbours. The average ranges from −1 for all blank to +1 for all darkest. Non-data neighbours and missing positions contribute zero. A positive adjustment reduces power among dark marks and raises it among pale ones. The negative adjustment reverses that rule. It applies to the training pattern, the recorded data and surrounding rows. Blank cells stay blank. Timing markers and the two power probes keep the standard commands. Each percentage is a maximum adjustment. For random shades most corrections are smaller. The separate 53% contrast trial changes the target for the darkest active shade, including timing marks, and has no neighbour correction. This percentage scales the measured contrast range after the 0.16 cap.

## Scope

The [24-row optical model](../aperture_next/band.py) renders six surrounding rows on each side of the twelve scored rows. The 405 nm pickup reads 25 nm to either side of centre with 32 passes on each side. Each data strip also experiences a shared sideways shift of up to 10 nm. Data and training reads run at a quarter of the original speed. The [reader](../aperture_next/wavelength_trials.py) applies timing correction, an 11-row optical filter, header and alignment retries and up to 16 rounds of expanded neighbour decoding. It receives the public pilots and expected address and length. The original file is used to score its output.

The three errors are random 1.25% peak-power scatter, 12.5 ps pulse-duration scatter and 3.75 nm placement scatter per axis. There is no additional gradual power change. The packet sizes are 684, 684, 676 and 676 user bytes at 148 nm spacing. The **455.79 GB** projection uses the circular packing estimate, which includes calibration and repair space. It is a target. This short experiment does not establish full-disc capacity or commercial drive behaviour.

## Reproduce

The [verification log](verification.txt) covers the neighbour rule and signal pairing. Use the standard-library [audit](audit.py) from the root folder to check recorded scores and geometry. Use the project [dependencies](../shape-requirements.txt) for the independent controller check. To regenerate the optical observations, work in a fresh extracted copy. The simulator reuses cached captures in its scratch directory if present. The [pairing test](check_bank.py) additionally needs the [control recordings](../robust_next/scenes.py). Scratch arrays are excluded from the archive.

```sh
python3 -B prebias_next/audit.py
python3 -B prebias_next/check_bank.py

python3 -B robust_next/scenes.py
python3 -B prebias_next/controller.py sweep
python3 -B prebias_next/controller.py follow
python3 -B prebias_next/controller.py reverse
python3 -B prebias_next/check_bank.py pair
python3 -B prebias_next/audit.py write
```

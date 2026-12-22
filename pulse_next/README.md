# Can the writer make the eight shades more forgiving?

**Changing write power according to nearby marks helped more than changing the seven shades.** Under 25% more scatter in power, timing and placement, reducing power near dark neighbours raised recovery from 16 to 32 of 72 packets. A fresh test improved from 56 to 67 of 108 packets. Even the improved setting left many gaps.

Imagine trying to write with seven grey pens plus the white paper. If two pens produce almost the same grey, small differences in how hard you press can switch the apparent shade. We changed the target greys and, in two trials, allowed the surrounding marks to influence the next pen stroke.

## What we held constant

We reused the [400.22 GB layout](../capacity_next/README.md) with 155 nm spacing, 160 nm between staggered rows, 14-site timing patterns, a 405 nm optical model and the same four hypothetical layer responses (140, 141, 152, 255). The user payloads were 632, 636, 616 and 616 bytes. The head took 32 passes from each of two positions at ±25 nm. On every packet strip both positions shared a lateral shift drawn uniformly from −10 to +10 nm. The [decoder](../read_next/hybrid.py) used neighbouring marks and could retry alignment and the known address and length. We scored only packets whose original bytes matched fully.

The original standard deviations for individual marks were 1% in peak power, 10 ps in pulse duration and 3 nm in position along each axis. Multiplying all three by 1.25 gives **1.25%, 12.5 ps and 3.75 nm**. The 1.10 test uses **1.10%, 11 ps and 3.30 nm**. These random errors also affect the two power probes and five known training strips. A [systematic power change](../refresh_next/README.md) across many marks is a separate problem.

## Eight settings under 25% more scatter

We wrote two strips per layer, 18 packets each. All candidates used the same random seeds for source bytes, marked positions, standardized write disturbances, lateral shifts and the read noise generators. Different reflected intensities can change the photon draws. Each candidate got a separate simulated write and read. The physical packet order matches the first two strips of a 360-strip region. Results here are before any repairs across packets or additional scans.

| Recipe | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Total of 72 |
|---|---:|---:|---:|---:|---:|
| Current, 70% and exponent 1.18 | 3 | 9 | 2 | 2 | 16 |
| Lower contrast, 55% | 5 | 6 | 0 | 1 | 12 |
| Higher contrast, 85% | 6 | 4 | 3 | 0 | 13 |
| Even targets, exponent 1.00 | 0 | 1 | 0 | 0 | 1 |
| Steeper curve, exponent 1.35 | 7 | 9 | 6 | 0 | 22 |
| Adjust spacing from calibration | 6 | 9 | 1 | 0 | 16 |
| Raise power near darker marks | 6 | 3 | 0 | 0 | 9 |
| Reduce power near darker marks | 7 | 13 | 11 | 1 | **32** |

[Five contrast and curve choices](screen.csv) · [Alternative spacing and neighbourhood trials](widen.csv) · [All comparisons](summary.csv)

Each row type gets a separate [power staircase](../paired_next/probe.py). From the measured response, we take the available contrast capped at 0.16. The percentage in the table is the fraction of this contrast used by the darkest shade. For a nonblank shade number k, the other targets follow (k / 7) raised to the listed exponent, with the same 1.18 exponent as before unless changed. Interpolation on the measured staircase then supplies the actual commands.

The spacing trial starts from the current recipe. We measured the mean and standard deviation for each shade using the last two known calibration strips. For each row type and layer we set the desired gaps proportional to the sum of the two neighbouring standard deviations, keeping both endpoints unchanged. We interpolated these back onto the starting contrast curve and averaged the eight resulting schedules. The seven fractions of the darkest mark were **0.111, 0.239, 0.376, 0.522, 0.675, 0.833 and 1**. The raw CSV's gamma field records the starting exponent for this case. These estimates came from the screen itself and do not provide independent confirmation.

For the neighbourhood trials we adjusted the command at each nonblank payload position by up to ±3.5%. The six nearest planned shades are scaled from −1 for blank to +1 for the darkest mark. We multiply the command by one plus or minus 0.035 times their mean, counting missing neighbours as zero. This rule also applies to the training patterns. Timing marks and probe commands stay fixed at their respective settings. This would require extra control of individual pulses. The stored command table is the starting bank before these adjustments.

## Fresh comparison

We selected the rule that reduces power near darker neighbours. It also raises power near paler ones. For example, a neighbourhood averaging shade 5.25 out of 7 lowers the pulse command by 1.75%. A plausible explanation is that the adjustment helps preserve contrast where the pickup blurs nearby marks together. The test does not isolate a single physical cause.

We changed the random seeds and tried three strips per layer, giving 27 packets per layer. Each row compares the current recipe with the neighbour adjustment at the same scatter. New matches and losses compare individual packet positions.

| Extra scatter | Current recipe | With adjustment | New matches | Previously matched packets lost |
|---|---:|---:|---:|---:|
| 25% | 56 / 108 | 67 / 108 | 17 | 6 |
| 10% | 108 / 108 | 108 / 108 | 0 | 0 |

At 25% more scatter, the layer counts were 9 to 12, 18 to 23, 15 to 18 and 14 to 14. The last layer showed no net gain. The difference between fresh and original baseline results also shows how much a few strips can vary.

The winning alternative was selected by packet matches, with mean first-pass bit score breaking any tie. The score is one minus binary logarithmic loss on the recorded bits. It is used only for evaluation. All strips in the fresh comparison use different seeds from the screen. The [power check](check_power.py) independently calculates the adjustment at all 18,360 data positions on a synthetic test strip. The timing-slip and clip counters in the raw tables are per session, repeated on each strip row. Each nine-character mask identifies exact matches by lane. [Fresh trial details](confirm.csv)

These tests cannot establish a capacity, whole-disc error rate or actual drive tolerance. The geometric capacity assumes the full layout works. Only a few packets at the start of each region were simulated. They use random-looking data and one modeled coating per layer.

## Reproduce the comparison

From the project root, the [audit](audit.py) checks the saved counts, masks, seeds, calibration-derived spacing, geometry and selection rule with standard Python. To regenerate the CSVs in a separate copy, use Python 3.12, the [project dependencies](../shape-requirements.txt) and [the simulator](shades.py). It uses two worker processes.

```sh
python3 -B pulse_next/audit.py
python3 -B pulse_next/check_power.py
python3 -B pulse_next/shades.py screen
python3 -B pulse_next/shades.py widen
python3 -B pulse_next/shades.py confirm
python3 -B pulse_next/audit.py write
```

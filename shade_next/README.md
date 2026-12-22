# Fainter marks on the two difficult layers

**The 155 nm simulation reached all 36 complete groups at a projected 362.18 GB.** We reduced the target contrast on the two layers that had lost data and reused the two successful layers from the previous test. One group needed both repair packets. A physical drive would still have to demonstrate this precision.

What if we used a pen that lays down less ink? Neighbouring marks might run together less, but fainter marks might also become harder to distinguish. The test keeps eight shades on both rows, including the unwritten state. It varies the spacing between shades and the darkest target. The disc model, blue-violet wavelength, optics, pulse length, interleaving and packet code stay the same.

## What changed

The [previous 155 nm run](../adaptive_next/results/limit.csv) recovered every packet on layers 0 and 1, but lost 45 and 20 packets on layers 2 and 3. This experiment retests those two difficult layer models, 152 and 255. It leaves layers 0 and 1 unchanged. At 155 nm between centres on all four layers the target is **362.18 GB**. The [split layout](../adaptive_next/README.md) uses 160 nm spacing on the last two layers and projects to 356.52 GB.

The [power calibration](../paired_next/probe.py) measures isolated marks at 21 command values on each row type. It sweeps 0.60 to 1.60 times the model's layer power reference. The reader measures the drop in the square root of the reflected intensity. Call the largest measured drop, capped at 0.16, the available contrast. We independently interpolate the two measured curves to find the seven power settings needed for grooves and for lands.

For active shade number *k*, the target is

```text
available contrast × fraction × (k / 7) raised to the exponent
```

The old setting used a fraction of 1 and an exponent of 1.18. The best short test used a fraction of **0.70** and the same exponent. Because the assumed material response is nonlinear, reducing target contrast by 30% needed a smaller reduction in laser power. Power probes stay unchanged and the subsequent timing marks, training patterns and data all use the selected settings.

## Short tests at 155 nm

Each pair used the same data and random seed for the respective layer. Each setting gets a freshly computed simulated optical observation. The first screen used two data strips on each of the two layers, giving 36 packets per setting. We ranked by exact packet count after joint decoding. Among settings with equal counts we used the mean first-pass bit score, one minus the binary logarithmic loss against the true encoded bits. That score is for comparing designs offline. The reader receives no answers. A fresh paired check used eight strips per layer and new seeds.

| Test | Contrast fraction | Exponent | Exact after retry | First-pass bit score |
|---|---:|---:|---:|---:|
| Screen, earlier setting | 1.00 | 1.18 | 35/36 | 0.798 |
| Screen | 0.85 | 1.18 | 36/36 | 0.803 |
| Screen | 0.85 | 1.35 | 36/36 | 0.803 |
| Screen | 0.70 | 1.18 | 36/36 | 0.807 |
| Fresh check, earlier setting | 1.00 | 1.18 | 139/144 | 0.793 |
| Fresh check | 0.70 | 1.18 | 144/144 | 0.804 |

The first pass alone got 0/144 using the old setting and 4/144 at the reduced contrast. The [decoder using neighbouring marks](../joint_next/README.md) remains essential. It retries the measured signal without more scans.

[All 11 candidate settings](screen.csv) · [Fresh paired checks](check.csv) · [Summary](summary.csv)

## Full repair groups

**The change brought all 18 groups on the two retested layers back intact.** Using the earlier seeds and 120 strips per layer, the two difficult layers lost four packets after joint retries, compared with 65 at full contrast. All four losses occurred on layer 3. One group lost two and two groups lost one each. The extra recovery code repaired every loss. One additional rejection in the worst group would have broken this result.

| Layer | Earlier direct matches | Revised direct matches | Complete groups before and after |
|---|---:|---:|---:|
| 0, unchanged | 1,080 | 1,080 | 9 → 9 |
| 1, unchanged | 1,080 | 1,080 | 9 → 9 |
| 2, reduced contrast | 1,035 | 1,080 | 0 → 9 |
| 3, reduced contrast | 1,060 | 1,076 | 6 → 9 |
| Combined | 4,255 | 4,316 | 24 → 36 |

The new simulation covered **1,265,904 user bytes** in two layers and compared every recovered group to the original bytes. The first two layers reuse their successful rows from the earlier 155 nm results. Combining them gives **2,531,808 user bytes** and a **362.18 GB projection**, about 1.6% above split spacing. This comparison uses the same source bytes and calibration seeds for the paired conditions. The optical signal changes with power. The decoder knows the fixed payload length and does not have to infer a choice between several sizes.

On the two rerun layers the brightest write commands moved from 1.60 times the layer reference down to 1.34–1.36 times. Those ratios apply only within the model.

## Does reducing the contrast always help?

A [fresh comparison on four other coating models](transfer.csv) recovered 144/144 packets with either setting. There was no consistent direction before retries. Reducing contrast gave models 149 and 154 more exact packets on the first pass, and models 264 and 256 fewer. These were four strips per model, under nominal conditions, selected from alternatives with compatible cached thermal tables. They give little information about rare failures. Keep the stronger setting available for other materials.

[Long-run observations](long.csv) · [Earlier 155 nm results](../adaptive_next/results/limit.csv) · [Checks](verification.txt)

## Assumptions and reproduction

The simulation assumes 405 nm light, 0.85 numerical aperture, 2 ns pulses, 32 passes per read, 3 nm mark placement scatter per axis, 1% power scatter, 10 ps pulse-duration scatter, 160 nm between staggered groove and land rows and separate calibration on each layer. The reader knows the local layer, addresses and fixed 596-byte payload size. The earlier benchmark also inferred the packet size correctly on all four of these regions. The encoder generates synthetic user data separately for each packet. The first five known strips train the reader after two calibration strips. Each protected group has 118 user packets and two repair packets. Each strip contains nine interleaved packet positions. Only the long trial transmits the recovery packets. The [geometry](../ROADMAP.md) charges for all these costs.

Models 152 and 255 are hypothetical thermal responses. Tests of different seeds on those same models give limited evidence about a real blank. Nothing here establishes the repeatability of eight powers on a disc, commercial drive access, production yield, cross-layer isolation, long-term data retention or full-disc error rates.

Use Python 3.12 with the [project requirements](../shape-requirements.txt). The [audit](audit_shades.py) requires only the standard library. It checks the recorded counts, commands, geometry, matching seeds and lane-level losses. Starting in the project root, the first command checks saved results. Run the remaining commands in a separate copy to regenerate them. The [simulator](scan_shades.py) uses two worker processes, overwrites this study's CSVs and builds missing thermal lookup tables as needed.

```sh
cd shade_next
python3 -B audit_shades.py
python3 -B scan_shades.py screen
python3 -B scan_shades.py check
python3 -B scan_shades.py long
python3 -B scan_shades.py transfer
python3 -B audit_shades.py
```

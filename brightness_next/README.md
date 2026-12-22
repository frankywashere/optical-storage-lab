# Does a fourth brightness bit buy more capacity?

**Keep eight levels on both rows.** Sixteen levels squeeze twice as many settings into the same measured brightness range. That adds one raw bit per site, but the receiver confuses neighboring shades more often. At the same payload, the extra error correction in the 16-level format failed to make up the difference on difficult simulated coatings.

## Matched comparison

Each entry counts exact decoded packets out of 72. Each profile uses one difficult response for each of the four layers, two new strips per response and nine packets per strip. The first number for each mode is the number of levels in the groove. The second is the number on the land halfway between grooves. A blank counts as one level. The GB column assumes successful recovery on all four layers and includes a 118/120 group recovery reserve. The large numbers in failed rows describe attempted formats.

| Profile | User bytes per packet | Attempted GB | 8 / 8 | 16 / 16 | 16 / 8 | 8 / 16 |
|---|---:|---:|---:|---:|---:|---:|
| 165 nm nominal | 596 | 340.23 | 72 | 63 | 72 | 72 |
| 165 nm nominal | 636 | 363.06 | 56 | 29 | 39 | 40 |
| 165 nm nominal | 676 | 385.89 | 1 | 0 | 2 | 0 |
| 170 nm stress | 456 | 252.65 | 72 | 2 | 48 | 43 |
| 170 nm stress | 496 | 274.81 | 40 | 0 | 0 | 2 |
| 170 nm stress | 536 | 296.98 | 0 | 0 | 0 | 0 |

At the 596-byte nominal setting, 8 / 8 and 16 / 16 had 2.85% and 9.92% raw bit errors respectively. At the 456-byte stress setting the corresponding rates were 8.42% and 17.16%. [Complete screen](screen.csv)

## What about twelve levels?

A separate [pilot experiment](twelve.py) compared 8, 12 and 16 levels on both rows. Each entry covers 146,880 random sites across the same four difficult layer models. Each model used the same power probe, five training strips and two fresh test strips. The score is log₂ of the level count minus the average log loss in bits for the true symbol. Higher scores mean the receiver learned more from each site. A shade error occurs whenever its single most likely guess is wrong.

| Levels | Nominal score, bits/site | Nominal shade errors | Stress score, bits/site | Stress shade errors |
|---|---:|---:|---:|---:|
| 8 | 2.677 | 8.49% | 2.158 | 25.01% |
| 12 | 2.739 | 24.58% | 2.134 | 44.95% |
| 16 | 2.740 | 38.37% | 2.117 | 57.29% |

Twelve levels nearly matched sixteen on the nominal score while making fewer wrong shade guesses. The gain over eight was only 0.063 bit per site. Under stress, eight scored highest on all four layers. These are pre-correction symbol measurements. They do not show how many bytes a twelve-level file code would recover. [Results by layer](twelve.csv) · [Checks](twelve_checks.txt)

## Could the software choose the number of shades?

After this screen I froze a rule using only public, known test patterns, then ran it on different model IDs and fresh files. A pilot is a recording of symbols whose intended values the reader knows. A separate sixth pilot measures how well the reader can distinguish the values learned from the first five. The score subtracts the average binary log loss from the number of raw bits per site. This measures how informative the reader's confidence is, including a large penalty for confidently wrong guesses.

- **Fixed 8 or fixed 16** uses the original profile-specific packet size. The sixth pilot is logged for analysis and plays no role in the fixed policy.
- **Rate 8** keeps eight shades everywhere. It assigns more bytes to user data on layers that gave the reader more confidence.
- **Adaptive brightness** tests both 8 and 16. Each row type gets 16 only if its measured score improves by more than 0.10 bit per site. If the resulting pair is mixed, a fresh set of mixed pilots trains that reader. The score for the chosen format determines payload length.

For the two variable-size policies, calculate the mean score of the chosen pair and subtract 0.05 per row type using 16. Add 20 bytes for each complete 0.08 above 2.60 nominal or 2.12 stress, capped at 80 extra bytes. These engineering thresholds came from the screen. The calibration sees the intended pilot patterns and simulated measurements. The true material model and test file bytes never enter those decisions. The nominal or stress profile is specified in advance.

### Fresh holdout

The [holdout](holdout.csv) uses four strips per model. Each profile has the same four best-fitting coating models, IDs 169, 185, 270 and 60 in layer order. This gives 144 packets per four-layer scenario. GB estimates assume the observed layer-specific format choices apply across each entire layer.

| Policy | Nominal exact | Nominal GB | Stress exact | Stress GB |
|---|---:|---:|---:|---:|
| Fixed 8 | 144/144 | 340.23 | 144/144 | 252.65 |
| Fixed 16 | 144/144 | 340.23 | 46/144 | 252.65 attempted |
| Rate 8 | 144/144 | **351.81** | 144/144 | **259.64** |
| Adaptive brightness | 144/144 | 336.17 | 144/144 | 248.10 |

An extra layer 2 response, ID 150, tested an alternative coating hypothesis. Fixed 16 recovered 28/36 packets on it under each profile. Every other policy recovered 36/36 in each profile. It is excluded from the four-layer GB totals.

The two variable policies chose the same packet sizes. In layer order, those were 636, 616, 616 and 636 user bytes nominal and 456, 476, 476 and 496 stress. The brightness selector used 16 on both row types only on the fourth nominal layer. It kept eight everywhere else. The extra calibration erased any room gained under that policy. A more promising use of the pilot was to vary the fraction of each packet devoted to correction while keeping only eight levels. These brief runs don't test the variable-size format across a full layer or even a full calibration group.

### Could the group recovery code save the 16-level recording?

I also wrote two recovery packets through the optical model alongside 118 user packets. The [group test](recovery.csv) used new files and calibration seeds, one difficult coating per profile. In the nominal test on model 152, the eight-level version recovered 120/120 packets and all 70,328 user bytes. Sixteen levels recovered 84/120 and the group failed. Under stress on model 275, eight recovered 120/120 and all 53,808 user bytes. Sixteen recovered 0/120. Two recovery packets can replace at most two missing packets.

Here a single 120-packet group was mapped consecutively across nine lanes and 14 strips. Six filler packets on the final strip represent the next group and are excluded from the success counts. This is a shorter test than the [original 120-strip experiment](../DENSITY_NEXT.md), which used one separate group in each lane. Over nine contiguous groups the layouts spend the same space on parity, but their exposure to bursts of errors can differ. Rejected packets or wrong addresses count as erasures. No test accepted an incorrect packet. The two successful optical groups did not require erasure repair. The [checks](verification.txt) exercise the erasure decoder separately.

## Channel and space accounting

The scripts use the [framed channel](../paired_next/framed.py), [power probe](../paired_next/probe.py) and [woven placement](../density_next/weave.py). The 405 nm reader and 2 ns writes have 160 nm staggered groove/land row spacing. Nominal is 165 nm along the row with 32 scans, 1% power scatter, 10 ps pulse-width scatter and 3 nm placement scatter per axis. Stress is 170 nm and 16 scans, with the three scatter terms doubled, land heating at 90%, land phase at 30 degrees and an additional 3 nm per-row displacement. Optical integration uses 12 subpixels per site, analytic pupil overlap and the 8 nm thermal grid.

Two simulated strips probe 21 command levels from 0.60 to 1.60 relative to the layer's reference power. For each row type, interpolate the measured monotone response at fractions (i / maximum symbol) raised to 1.18 of the measured contrast capped at 0.16. An unexposed site has command zero. Both modes use the same high-contrast timing marks. The mathematical channel uses its hidden model only to generate optical measurements. Neither the power-setting algorithm nor the decoder is given its parameters.

One packet has 2,040 sites. The fixed eight, mixed and fixed sixteen formats carry 6,120, 7,140 and 8,160 coded bits respectively. They share Gray labels, bit interleaving, a 4-byte address, 4-byte length, 4-byte CRC and the same family of LDPC codes with up to 60 decoder iterations. Remaining bits are LDPC parity. At 596 user bytes these parity budgets are 1,256, 2,276 and 3,296 bits respectively. Exact means byte-for-byte equality with the held-out packet. Rejected packets count as failures.

A strip of 12 rows by 1,620 sites includes four 20-site timing markers and 10 guard sites per row. Nine interwoven packets fill the rest. Each group carries 120 strips of packets, of which 118 strips' worth are user data. The fixed group occupies 127 strips including probes and training. Rate 8 needs 129 including an independent score pilot and a reserved strip for mode and length. Adaptive brightness needs 135 strips, or 141 if mixed pilots are needed. The format strip is charged in space but its own decoding is assumed. Matched conditions use identical payloads and initial seeds for the same settings. Policies taking the same decision reuse the same observations, so their counts must not be added.

For one layer, divide the 24–58 mm annulus by the area of a complete group and round down. Multiply by nine packets, 118 data strips and user bytes per packet. Each row's GB field assumes four such layers. A disc with different layer formats uses one quarter of each of the four corresponding GB fields. All GB are decimal. The small screens reserve group parity in this arithmetic. They evaluate packet correction alone.

## Limits

These trials describe a specific software model. The choice of coating responses, hypothetical land recording, nanometre positioning, command granularity, static calibration and unquantized readout are assumptions. Only simulated measurements were available for calibrating the power commands. The simulations omit neighbouring-layer reflections, time-varying tracking faults, scratches, ageing, filesystem space and replacement sectors. Short runs cannot predict whole-disc reliability. The model IDs held out here were used elsewhere in the project.

## Reproduction

Use Python 3.12 and the versions in [shape-requirements.txt](../shape-requirements.txt). Run commands from the project root. The audit reads saved CSVs, exercises every codec, checks that the new eight-level receiver agrees with the previous receiver and independently recomputes capacities and choices.

```sh
python3 -B brightness_next/check_levels.py
python3 -B brightness_next/twelve.py --check
```

To regenerate, use a separate working copy. The first command precomputes tables in brightness_next/cache and may be skipped if the relevant shared tables already exist in paired/results/cache. The optical runs use at most two workers each and replace the CSVs here.

```sh
python3 -B brightness_next/verify_levels.py warm
python3 -B brightness_next/verify_levels.py screen
python3 -B brightness_next/holdout.py
python3 -B brightness_next/recovery.py
python3 -B brightness_next/twelve.py
python3 -B brightness_next/check_levels.py
```

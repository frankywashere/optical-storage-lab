# Shorter timing marks on the same four layers

**The 12-site timing pattern raised the four-layer projection from 356.52 to 363.70 GB.** At the same data spacing as before, all 4,320 packets came back on a fresh simulated recording. The tests used a small part of the modeled disc area. The 7.18 GB gain is a geometric extrapolation.

The reader needs landmarks to know which stretch of a blurry scan belongs to which mark. We tried making those landmarks shorter, like narrowing the margins on a page. The payload, laser wavelength, spacing between data marks, number of brightness settings and packet correction budget stayed fixed.

## How the test works

Every simulated row has 1,530 data sites in three intervals plus four identical timing patterns and ten guard sites. Shortening each pattern from 20 to 12 sites returns 32 positions per row. A fixed area can then hold more strips with the same packets because strip length falls from 1,620 to 1,588 sites. This adds about 2.02% to the projection. The pattern is shared by all twelve rows and across the four layers. A one means the strongest mark and a zero means blank.

We screened six patterns on the [same channel](../paired_next/framed.py) as the [split layout](../adaptive_next/README.md). Payloads are fixed, 596 user bytes per packet nominally and 456 under stress. The nominal layer responses are 140, 141, 152 and 255 at 155, 155, 160 and 160 nm respectively. Stress uses responses 275, 269, 264 and 256 at 165 nm throughout. Both retain eight brightness states, alternating packets on staggered rows 160 nm apart, 2 ns pulses, a simulated 405 nm reader, two power probes, five training strips, the [joint decoder](../joint_next/README.md) and the same two repair packets per 120.

Within each profile and layer we use the same source bytes and initial seeds across the six layouts. Changing the strip length changes the physical pattern and the sampled noise arrays. The comparison holds the error distributions constant. The reader knows the timing pattern and fixed packet length. It has to locate the pattern on each pass. The simulated true delay is used only to score the timing error after the reader has chosen its alignment.

## Which patterns survived?

Each row of the table represents two data strips per layer and profile, with 72 packets per profile. A slip is an alignment error greater than half of one mark spacing at a timing pattern. Slip counts include the five training strips and the data strips on all four layers, excluding both power probes. There are 43,008 alignment comparisons under nominal conditions and 21,504 under stress per pattern. A complete packet match requires identical bytes. A packet with the wrong address or checksum cannot repair another.

| Sites | Timing pattern | Nominal passes | Stress passes | Nominal / stress slips | Nominal GB attempted |
|---:|---|---:|---:|---:|---:|
| 20 | `00011100011001111000` | 72/72 | 72/72 | 0 / 0 | 356.52 |
| 14 | `00011110011000` | 72/72 | 72/72 | 0 / 0 | 361.88 |
| 12 | `001110001100` | 72/72 | 72/72 | 0 / 0 | 363.70 |
| 11 | `00001111000` | 42/72 | 55/72 | 0 / 0 | 364.62 |
| 9 | `000111000` | 54/72 | 66/72 | 0 / 0 | 366.47 |
| 7 | `0011100` | 42/72 | 47/72 | 156 / 35 | 368.34 |

The selection rule was to use the shortest tested marker that recovered every packet under both profiles with no clipped write commands, no wrong accepted packets, no slips and a worst observed timing error below 30% of one site. This is an exploratory selection rule. We tested one pattern per length. The experiment cannot determine the shortest possible marker, or separate the effect of the pattern's specific shape from its length.

The 12-site marker uses a three-mark cluster followed by a shorter two-mark cluster. The shorter single-cluster candidates lost packets even when no timing errors exceeded half a site. Small alignment errors can be enough to lose the brightness distinctions we need. The seven-site marker also lost its place by more than half a site on 191 comparisons. These readings indicate how the patterns affected alignment in this model. They do not identify the cause of every packet loss.

[Six-pattern results](screen.csv) · [Grouped measurements](summary.csv) · [Selection and accounting checks](audit.py)

## Checks on fresh recordings

The follow-up uses completely new seeds for user data, power probes, training marks and simulated errors on the same layer response models. Every test in this section uses the selected 12-site timing marker.

| Trial | Projected GB | First pass | Joint decoder | Slips | Groups restored |
|---|---:|---:|---:|---:|---:|
| Long nominal | 363.70 | 2,324/4,320 | 4,320/4,320 | 0 | 36/36 |
| Fresh nominal | 363.70 | 159/288 | 288/288 | 0 | — |
| Fresh stress | 265.55 | 280/288 | 286/288 | 0 | — |

The long nominal test checked 768,000 timing positions. The largest error at any one of those positions was 16.37 nm. All complete groups together contained 2,531,808 verified user bytes. With eight payload strips per model, the fresh nominal and stress trials give separate checks on new files, calibration and simulated errors. The 265.55 GB stress layout missed two packets on response 256 in this second short trial. We did not run a full repair group at that setting, so the capacity remains unverified. No test accepted a wrong packet.

The short tests reserve room for repair packets when calculating capacity. Only the long trial sends all 118 data packets plus both repair packets per group through the optical model. Each of nine packet positions across the 120 strips creates a separate group on each layer. The reader can reconstruct two erasures per group provided the surviving packets are correct. Decimal GB is a projection onto an ideal annulus between radii 24 and 58 mm, rounded down to complete 127-strip regions per layer. Each CSV row's gb_equiv assumes four equal layers. We average the four values to allow different spacing by layer.

**Limits.** The reader starts within a local timing window and has a known marker template. We did not simulate finding the first region on a spinning disc. The test still assumes that the land between grooves can carry readable marks, that individual powers are controllable and that repeated raw scans are available. The four layers are simulated separately. Cross-layer reflections, fingerprints, variable servo faults, long-term drift, spares and filesystem space are outside this trial. No hardware was used.

## Reproduction

With Python 3.12 and [the numerical dependencies](../shape-requirements.txt), use a separate extracted copy. The audit needs only Python's standard library, the saved CSVs here and [the split layout results](../adaptive_next/results/split.csv). Regeneration replaces the tables and prepares thermal caches under paired/results/cache. Use these commands from the project root.

```sh
cd clock_next
python3 -B audit.py
python3 -B -c 'import test_clock, thermal; [thermal.build((m,8)) for m in (140,141,152,255,275,269,264,256)]'
python3 -B test_clock.py screen
seq=$(python3 -B audit.py --choose)
python3 -B test_clock.py full "$seq"
python3 -B test_clock.py fresh "$seq"
python3 -B audit.py
```

[Simulation code](test_clock.py) · [New four-layer blocks](full.csv) · [Fresh short trials](fresh.csv)

# Can the same disc use different recording densities?

**Yes, in the simulation.** The longest successful high-density test packed marks a little closer on two layers. At 155 nm between centres on layers 0 and 1 and 160 nm on layers 2 and 3, all **2,531,808 user bytes** came back. Scaling those layouts to four ideal recording areas gives **356.52 GB** after modeled correction and calibration costs. The commercial rating is still 128 GB.

Think of a page written with a pen that bleeds through on some sheets. Use slightly bigger handwriting on those sheets. On each sheet the writer can also reserve extra room to repeat information when the test pattern is blurry. We tried both ideas. In the long high-density run, spacing made the difference. All four test regions picked the most protective packet size.

[Summary of all trials](results/summary.csv) · [Checks](results/verification.txt) · [Space calculation](../ROADMAP.md) · [Neighbour-based decoder](../joint_next/README.md)

## How far we pushed it

These four-layer trials each cover 120 payload or repair strips on each of four model responses, one per layer. A successful group requires every user byte in that group to match the source. See [the long runs at fixed spacing](results/limit.csv), [the split spacing](results/split.csv) and [the earlier 160 nm control](../joint_next/protected.csv).

| Conditions and distance along a row | Projected GB if successful | First pass | After using neighbours | Complete groups after repair |
|---|---:|---:|---:|---:|
| Nominal, 160 nm, previous control | 350.86 | 3,965/4,320 | 4,320/4,320 | 36/36 |
| Nominal, 155 nm throughout | 362.18 | 757/4,320 | 4,255/4,320 | **24/36** |
| Nominal, 155 / 155 / 160 / 160 nm | **356.52** | 2,604/4,320 | 4,320/4,320 | **36/36** |
| Stress, 165 nm throughout | **260.31** | 4,288/4,320 | 4,311/4,320 | **36/36** |

The 155 nm trial lost 0, 0, 45 and 20 packets on the four layers after retries. Every recovery group on layer 2 was missing more than its two repair packets could replace. On layer 3, three more groups failed. We chose the split spacing from that pattern, then held the layout fixed for new data, power probes, calibration and noise seeds. That makes the new result a check on fresh scans of those same coating models. The spacing decision uses the layer number. The software has no prior measurement telling it which spacing to choose on an actual blank.

In the stress trial the final nine losses were spread across eight groups. The repair code restored them all. The tightest group spent both repair packets, so just one more loss in that group would have broken the result. All **1,937,088 user bytes** matched. The earlier [238.61 GB layout](../DENSITY_NEXT.md) has additional displacement and numerical checks. Keep it as a control.

Each row uses its own seed. Within one row the first pass and the retries use identical observations. The reader knows the profile, timing geometry, assumed layer, start of the local region and possible packet sizes. For the adaptive tests it discovers the recorded size from the first strip. The earlier control had a known size. No accepted incorrect packets were observed. Counts after decoding include both user packets and the repair packets.

## What happened on other possible coatings?

We sorted the candidate layer responses by their earlier fit score, excluded the development and long-test IDs, and selected six from each layer's range. These are **24 alternatives**, six per layer. They share a reaction model. A real blank has four layers. The table averages across alternatives with equal weight. These averages illustrate how extra room might vary with the coating. They are not estimates of manufacturing yield.

| Short checks on 24 alternatives | Exact packets | Average projection |
|---|---:|---:|
| Nominal, 165 nm, fixed payload | 1,080/1,080 | 340.23 GB |
| Nominal, 165 nm, adaptive payload | 1,080/1,080 | 355.45 GB |
| Stress, 180 nm, fixed payload | 1,080/1,080 | 238.61 GB |
| Stress, 180 nm, adaptive payload | 1,080/1,080 | 258.67 GB |
| Nominal, 160 nm, adaptive and joint | 864/864 | 354.78 GB |
| Stress, 170 nm, adaptive and joint | 864/864 | 260.96 GB |
| Nominal, split spacing, adaptive and joint | 864/864 | 358.48 GB |
| Stress, 165 nm, adaptive and joint | 864/864 | 263.64 GB |

In the final two rows, 4 of 24 nominal responses and 7 of 24 stress responses chose a 20-byte increase. The respective first passes recovered 855 and 864 packets. Each of these short runs tests four or five strips per response, charging for group parity in the space calculation. Only the long runs send a complete set of repair packets through the optical simulator.

[Fixed and adaptive](results/panel.csv) · [Joint decoding](results/extra.csv) · [Split and stress checks](results/transfer.csv) · [Results by trial](results/summary.csv)

## How the recording rate is chosen

A short pattern that both sides know is called a pilot. Two power staircases and five pilot strips already take up space in [the previous layout](../DENSITY_NEXT.md). The two staircases measure the simulated response of grooves and lands separately. In the five pilots we use three for fitting, a fourth for estimating scatter and a fifth for predicting the known bits. We then swap the last two and take the lower confidence score. The writer sees no test file outcomes when making this decision.

The score rewards confident correct predictions and penalizes confident errors. It is one minus the mean base-two logarithmic loss on the known bits. The transmitter chooses the largest user payload for which (payload + 12) / 765 plus a safety margin fits under this score. If none qualify, it tries the smallest payload anyway. The margins are empirical choices informed by [development pilots](results/pilots.csv). They give no guarantee of recovery.

| Profile | User payload choices in bytes | Margin | Scans |
|---|---|---:|---:|
| Nominal | 596, 616, 636, 656 | 0.075 | 32 |
| Stress | 456, 476, 496, 516 | 0.110 | 16 |

Every choice uses eight grades and 765 coded bytes per packet. An extra 20 bytes of payload costs 20 bytes of correction. Two bits in an existing four-byte local packet address signal which of the four modes the writer chose. The remaining address bits identify a packet in this local test. A production system would still need an index to locate any region and a way to recognize the format from an arbitrary position.

In [the six-model comparison](results/compare.csv), choosing the largest payload everywhere delivered 140/216 packets nominally and 215/216 under stress. Both calibration and the smallest fixed payload delivered all 216 in each case. Identical modes reuse observations. In the [long adaptive-only trial](results/full.csv), the four difficult nominal responses selected 616, 616, 596 and 596 bytes. All 36 groups passed, for a projection of 345.94 GB. Under stress, all four selected 456 and all 36 groups passed at 238.61 GB. A [finer numerical grid](results/fine.csv) passed 216/216 per profile at these wider spacings. We have not repeated that finer-grid check at split spacing.

## When the reader cannot tell which format was used

The original reader tried the allowed packet sizes on the first strip. It looked for a valid checksum and an address matching both the expected position and the size code. At 155 nm, three of four regions had no such match, so the reader gave up on those regions. The [first version](results/combined.csv) recovered only 72/288 after retries.

The [revised reader](fusion.py) tries the joint decoder for each allowed size if that happens. It accepts a unique matching size, then rereads the stored observations with that size. The [same four seeds](results/seek.csv) yielded 285/288. A longer run still lost entire groups. The ability to discover a format is a separate problem from recovering its contents. The short stress test at 160 nm only reached 281/288, so we stepped back to 165 nm for the long run. Neither result establishes a physical limit.

## Repeat the decode at home

The [separate replay program](replay_rate.py) accepts four files containing aligned scan values and known pilot symbols. The input excludes the original user bytes, actual rate choice, power settings and true coating parameters. The large capture is the same simulation repeated with saving enabled. Its [recorded results](results/record.csv) must match [the first split run](results/split.csv) exactly. This is a reproducibility check using identical seeds. It adds no independent trials.

The small recording uses two payload sizes and exercises mode detection on 36 packets. The larger one includes all 4,320 recorded packets in the split-spacing run, including 72 repair packets. The output orders user packets by layer, strip and packet position. The check operation compares the result with separate reference bytes and also requires rejection when all payload strips of layer 0 are erased.

Use Python 3.12 with [the pinned numerical libraries](../shape-requirements.txt). Run these commands from the project root. The decode command creates a new output file and refuses to overwrite it.

```sh
cd adaptive_next
python3 -B audit_rate.py
python3 -B replay_rate.py check results
python3 -B replay_rate.py check results/record
python3 -B replay_rate.py decode results/record my-recovered-file.bin
```

[Replay record](results/long_replay.txt) · [Writer and rate selection](rate.py) · [Reader and combined tests](fusion.py) · [Independent arithmetic and count audit](audit_rate.py)

To regenerate every result in this chapter, use a separate extracted copy. The scripts replace their own outputs. The optical simulation builds missing thermal tables on demand. The last number in each command controls how many worker processes run. The pilot script uses four.

```sh
cd adaptive_next
python3 -B pilots.py
for s in compare panel full fine
do
    python3 -B rate.py "$s" 3
done
for s in combined replay extra seek limit split transfer record
do
    python3 -B fusion.py "$s" 3
done
python3 -B audit_rate.py
python3 -B replay_rate.py check results/record
```

## What this still assumes

The [channel model](../paired_next/framed.py) uses 405 nm illumination, 2 ns writes, 160 nm between staggered rows, 12 optical subdivisions per site and an 8 nm thermal grid. The fine check uses 16 subdivisions and 5 nm. Nominal writing assumes 3 nm placement scatter on each axis, 1% peak-power variation and 10 ps duration scatter. Stress doubles these, adds a 3 nm per-row shift, weakens land heating by 10% and adds a 30-degree land phase offset.

Both profiles assume a writable land, enough control to choose the power of individual marks and access to the raw reflected signal. The model simulates each layer separately, so it cannot catch interference between layers. It also leaves out large tracking defects, scratches, wear, ageing and long-term drift. We have no physical calibration for a commercial blank in this format. Even the passing tests are far too small to establish an error rate for an entire disc.

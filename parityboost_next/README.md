# Can stronger error correction save a dense recording?

**On the same 144 simulated packets, the earlier reader recovered 27. The strongest retry here recovered 57.** Every accepted packet matched its original address and bytes. This recovered 38,724 user bytes. The 87 missing packets would overwhelm the proposed repair budget if that loss rate continued.

The idea is to let the reader and the error-correcting code exchange guesses about uncertain marks. A parity check can reveal that one mark is probably different from its initial reading. A neighbouring dark mark can also tell the reader why that reading was suspect. Keeping those clues between rounds helped more when we included how the neighbours' brightness affects the measurement error.

## Fixed observations

We reproduced the four layer totals in the [455.79 GB stress test](../aperture_next/results/strongest.csv) before changing the receiver. We used four fresh strips per layer from that earlier test. Each strip carried nine packets. The payloads were 684, 684, 676 and 676 bytes per packet, or 97,920 bytes altogether. Each layer had its own training patterns. The simulated write scatter was 1.25% peak power, 12.5 ps pulse duration and 3.75 nm on each position axis. Mean power was fixed.

We kept the same 148 nm spacing, 24-row optical simulation with the central 12 decoded, 64 passes, and quarter-speed reader. All retries used the same calibrated observations, lateral shift estimates and five public training strips. We generated no new optical views. The stress results influenced which settings we tried, so this is an exploratory comparison on a shared sample. It is not an independent validation on new files.

## Packet results

| Change | Exact packets out of 144 |
|---|---:|
| [Original receiver](baseline.csv) | 27 |
| [Keep messages between rounds, normalized min-sum](min.csv) | 25 |
| [Sum-product, 20 rounds](sum.csv) | 28 |
| [Reduce the initial optical confidence by 15%](low.csv) | 29 |
| [Increase it by 15%](high.csv) | 28 |
| [45 rounds with more checks](long.csv) | 33 |
| [20 rounds with softer feedback](soft.csv) | 33 |
| [32 neighbours, two brightness adjustments disabled](flat.csv) | 38 |
| [32 neighbours with both adjustments](full.csv) | 48 |
| [56 neighbours with both adjustments](large.csv) | 55 |
| [32 neighbours, softer feedback and 32 rounds](mild.csv) | 48 |
| [56 neighbours, softer feedback and 32 rounds](trial.csv) | 57 |

[Per-layer results, packet counts and exact payload bytes](summary.csv) include a union row. It counts distinct packet locations recovered by at least one method. The methods can miss different packets. The union assumes one can retain all checked results. The 57-packet method already contained every success in this union. We did not run a complete file test.

## How the decoder works

[Prep](prep.py) reproduces the [earlier reader](../aperture_next/strongest.py), saves each site's eight likelihoods and measures the differences between each possible shade and the observation. The new decoder starts with no accepted packets. It has the packet length and expected local address. The payload and checksum remain unknown.

[The decoder](decoder.py) retains its parity messages while the optical estimates change. Normalized min-sum approximates a check by the weakest remaining evidence scaled by 0.8. Sum-product combines all the evidence for a check, allowing for several weak bits at once. For numerical stability the routine clips the input of its logarithmic transformation. Each standard run allows three parity sweeps per optical update, followed by up to 26 final sweeps. The long run allows four per update. Feedback carries a weight of 0.90, reduced to 0.65 for the softer trials. Accepted packets must satisfy all parity checks, length, checksum and local address. The scorer then compares those exact bytes to the original file.

[The brightness model](adjust.py) fits separate predictors for land and groove from the last two known training strips. It skips neighbours outside the middle 12 decoded rows. The two radii of 3.1 and 4.2 are in staggered grid units, giving up to 32 and 56 neighbours. We allow a neighbour's shade to change the expected error and estimate how surrounding shades change the noise variance. Each candidate shade at the target site can receive a different correction. In the 38-packet control, the terms that depend on the candidate shade and the change in noise variance with surrounding brightness are disabled after fitting. Its other predictors still use neighbour brightness. The paired 38 to 48 comparison measures the two adjustments together. The final brightness trials vary update count and feedback weight together.

## Reproduction

From the project root, the audit reads the stored tables with the Python standard library.

```sh
python3 -B parityboost_next/audit.py
```

To rerun the models, use the existing [dependencies](../shape-requirements.txt), a fresh extracted copy and the [matched scene generator](../robust_next/scenes.py). This creates temporary observations and thermal tables. The commands below generate observations once. They reuse them for every method.

```sh
python3 -B robust_next/scenes.py
cd parityboost_next
python3 -B prep.py
for name in min sum low high long soft
do
  python3 -B decoder.py "$name"
done
for name in flat full large mild trial
do
  python3 -B adjust.py "$name"
done
python3 -B audit.py save
```

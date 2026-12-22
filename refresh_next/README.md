# Can the reader use a file to recalibrate itself?

**Yes, for modest gradual changes in this model.** When the simulated write power rose by 2% over seven strips, a reader using its original calibration recovered 140 of 252 packets. Updating the expected shade values from the packets it had just recovered brought all 252 back. The software used the same readings and the same five known strips in both cases.

Think of a printer whose ink slowly gets darker. A test chart at the top of the page tells us what each shade is supposed to look like. After we can read and check one line, we know which shades were used in that line, too. That gives us a new reference for the line below it. If the ink changes suddenly enough that we cannot read even one packet, the reader needs another way to get started.

This uses the [379.96 GB layout](../read_next/README.md). It adds no data space and removes no calibration marks. The purpose is to find out how far we can trust local calibration while the response changes.

## Gradual and sudden changes

The table counts packets that matched the original bytes, before any repair across packets. The same optical observations feed all three decoding policies. A higher number means that more packets came back exactly.

| Write power after the pilots | Original calibration | Update from decoded data | Update plus automatic retry |
|---|---:|---:|---:|
| Unchanged | 252/252 | 252/252 | 252/252 |
| Gradually up 1% | 252/252 | 252/252 | 252/252 |
| Gradually up 2% | 140/252 | 252/252 | 252/252 |
| Gradually down 2% | 150/252 | 252/252 | 252/252 |
| Suddenly up 1% | 247/252 | 249/252 | 252/252 |
| Gradually up 3%, fresh | 109/288 | 288/288 | 288/288 |
| Gradually down 3%, fresh | 109/288 | 288/288 | 288/288 |
| Suddenly down 1%, fresh | 270/288 | 283/288 | 288/288 |
| Suddenly up 2%, fresh | 0/288 | 0/288 | 288/288 |
| Suddenly down 3%, shorter check | 0/144 | 0/144 | 144/144 |
| Suddenly up 5%, shorter check | 0/144 | 0/144 | 144/144 |
| Suddenly down 5%, shorter check | 0/144 | 0/144 | 144/144 |

With a sudden 2% increase, every first strip failed with the original settings. There were no readable packets to learn from. The automatic retry restored the first strip on all four layers, and the updated settings handled the seven following strips on each layer without any further retries. For the gradual 3% changes the number of packets the original reader recovered was coincidentally the same in both directions. The locations of the losses differed.

[Matched strips](screen.csv) · [Fresh recordings](verify.csv) · [Larger changes](hard.csv) · [All counts](summary.csv)

## How each reader makes its decisions

1. **Original calibration.** The writer measures the groove and the land separately. Five additional patterns train the receiver. The reference reader keeps its original estimate of the eight brightness values on each row type. All three methods use the same neighbour-assisted decoder, the original local packet indices and fixed packet size. No additional timing or sideways correction is enabled in these comparisons.
2. **Update from decoded data.** The error-correction decoder checks length and checksum. The reader also verifies the expected local packet address. It re-encodes each accepted packet to identify the shade that should have appeared at every position, including its parity bits. It averages the observed brightness estimate for each of the 16 shade and row combinations. At least 40 accepted positions per combination and strictly increasing shade means are required. These become the means for the next strip. Otherwise the last accepted calibration is kept. The model's original noise widths, filtering weights and neighbour coefficients stay fixed.
3. **Automatic retry.** If any packet is missing, we estimate the average and spread of the current strip's brightness values separately on the two row types. We shift and scale the original eight expected values to match. This assumes the encoded data use the shades roughly equally. The retry keeps previously accepted packets and fills missing ones only after the same checks. The reader updates its next calibration from these accepted packets.

The reader never receives the simulated power offset, coating model, payload or correct shade labels for the file. We compare the recovered packets with the original bytes only after decoding. A checksum can miss an error, and a wrong packet could bias the next calibration. This short test cannot quantify that risk.

## How the shift was simulated

After the initial power and calibration strips we multiplied all nonzero write commands by the same factor on each data strip. The change enters the thermal simulation before mark formation. A gradual change starts one step away from the original setting and reaches the stated total at the last strip. A sudden change starts at the full offset and stays there. The original random write variation and read noise remain. This models a systematic error in delivered power. It does not represent a measured change across any particular blank.

Each test used four layer response models, 140, 141, 152 and 255. Each strip holds nine packets of 616 user bytes. We retained 155 nm spacing, a 14-site timing pattern, 70% of the original target contrast, 2 ns pulses and the paired ±25 nm optical views with 32 read passes each. Both views observe the same marks. Calibration starts over for each condition. Within a stage, trials share the same pilot and payload seeds and starting settings. The verification and larger-change tests have fresh seeds. No profile simulates travel across a whole disc. The tests do not establish a radius or time interval for reusing a calibration.

## Where the retry could fail

Every optical test used random user data. We checked how the encoder alone handles a repetitive file. For one strip of all-zero user bytes, the most common shade occupied 76.56% of the marks. For random bytes the largest share was 12.89%. A reversible, public mask selected by packet position brought the zero example down to 12.85% and reversing it restored the original bytes. This indicates a way to reduce the bias of the automatic retry. It does not demonstrate reliable optical recovery of those unusual files. [Shade frequencies](occupancy.csv) · [Encoding check](occupancy.py)

All 316 matched strip comparisons finished without reported clipping, timing slips or accepted incorrect packets. The ±5% examples cover only four strips per layer. They test the specific synthetic multiplier. A coating with a changing response curve, independent land and groove effects or moving tracking errors could behave differently.

## Follow-up on the 400.217 GB layout

We repeated a short matched experiment with the [longer region and different layer payloads](../capacity_next/pooling.py). We kept the 155 nm spacing and 14-site markers, 70% contrast target, 64 passes and two viewing positions. Each strip now experiences an independent sideways displacement drawn uniformly from −10 to +10 nm. Both viewing positions share that shift. The same initial calibration scans, payloads, placement draws and shifts are used across conditions. The two readers receive precisely the same observations within each condition.

The [hybrid reader](../read_next/hybrid.py) performs joint decoding, can recenter each scan and can use the packet's known address and length when retrying. Both columns use this reader. The updated version also learns the shade means from accepted packets and tries the automatic brightness adjustment on a failure. The address and length checks reflect 632, 636, 616 and 616 user bytes on layers 0–3.

| Power change with moving pickup | Hybrid reader | Hybrid with calibration updates | Strips using brightness retry |
|---|---:|---:|---:|
| Constant power | 180/180 | 180/180 | 0/20 |
| Rising to +3% | 44/180 | 180/180 | 0/20 |
| Sudden +2% | 0/180 | 180/180 | 4/20 |

These are five strips per layer, representing addresses 120–124 of a longer region. We generate the same type of protected data and address mapping as that experiment. We skip the earlier data positions and begin with the five original calibration strips. The gradual change happens across the five sampled strips in steps of 0.6 percentage points. The optical exposure, timing and lateral-offset seeds follow the local sample order for the paired reads. We do not simulate cumulative heat, a full disc, elapsed storage time or group repairs here. This checks how well the decoder copes with a changed local response. It gives no evidence of how frequently an actual disc would need fresh calibration.

[Matched strip results](expanded.csv) · [Totals](expanded_summary.csv) · [Follow-up simulation](expanded.py) · [Count and geometry audit](audit_expanded.py)

## Reproduce

Use a separate copy of the project with Python 3.12 and the [numerical dependencies](../shape-requirements.txt). The optical runs use two workers, build missing thermal tables as needed and replace their own CSVs. The audit needs only the standard library.

```sh
cd refresh_next
python3 -B renew.py screen
python3 -B renew.py verify
python3 -B renew.py hard
python3 -B occupancy.py
python3 -B audit.py
python3 -B expanded.py
python3 -B audit_expanded.py
```

[Optical simulation and update rules](renew.py) · [Count checks](audit.py)

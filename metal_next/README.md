# Does the Mac GPU speed up the 475 GB reader?

**Yes, for groups of packets.** On an Apple M5, the packet decision loop fell from **7.44 to 5.32 seconds** on 32 strips, about 28% less time. This compares one warmed CPU worker with a CPU worker that sends one part of the job to Metal. We used the existing [five-pulse simulated recordings](../region_next/README.md) at 25% higher random laser error.

The reader repeatedly checks whether bits in a packet agree with one another. Within a packet, changing one guess affects later guesses. We kept those checks in order and gave the GPU many independent packets at once. The CPU still estimates the eight shades, accounts for neighbouring marks, checks addresses and checksums, and repairs groups.

## Time spent on the checks

| Packets sent together | CPU | GPU including transfers | Speed ratio |
|---:|---:|---:|---:|
| 9 | 5.35 ms | 3.78 ms | 1.42× |
| 72 | 36.40 ms | 7.31 ms | 4.98× |
| 288 | 135.63 ms | 26.63 ms | 5.09× |

The [isolated measurements](measurements.csv) cover the first three check passes on real input to the simulated decoder. Each figure is the median of five warm runs, alternating order. The two methods agreed on the signs of all 1,762,560 bit estimates in the largest batch. Neither passed any complete packet in those first three passes.

## Do the faster checks recover the same data?

The [full decision loop](timings.csv) used the same 32 strips sampled evenly across layer 2 after ten scans. We warmed both versions on one strip and timed each twice in reverse order. This includes deciding shades, rerunning checks, changing estimates and accepting packets. Model fitting, estimating the optical signal from sensor readings, later group repair and auxiliary scans are outside these times. Other work ran concurrently, so timing varies.

The CPU alone accepted 207 of 288 packets and the hybrid accepted 208. **All accepted packets were correct** against the independent reference. The GPU used 32-bit arithmetic and a different summation order, while the CPU used 64-bit arithmetic. Small differences can grow over many rounds. The [per-strip results](packets.csv) show the hybrid missed one packet the CPU recovered and gained two others. This sample gives no reason to expect a reliability gain.

The actual Metal commands occupied about 0.17 seconds. The whole checking step including moving data and waiting took 0.68 seconds of the 5.32-second hybrid loop. Speeding up the remaining work on the CPU, or moving more steps together onto the GPU, is likely more valuable than further tuning that one kernel.

## Full first layer

The [hybrid replay](layer.py) recovered **2,191,968 bytes across all 18 groups** of the layer 0 calibration region. It read the ten-pass averaged observations and training labels without consulting previous decisions. The [tiled pass](layer.csv) accepted 2,988 of 3,240 packets. The existing [CPU repair](repair.csv) supplied the final 252 without asking for more observations. The [timings](total.csv) show 60.68 seconds from fitting through the initial pass and 22.41 seconds for repair. This separate run used a different load and includes preprocessing. It does not establish a layer-wide speedup. The experiment covers one region on one layer.

## Reproduction

For a fast check of the archived packet bytes and layer data, run the audit from the project root. The audit uses no GPU. To regenerate the tables, run all four commands in order on a Mac with the original Python dependencies, Clang, Foundation and Metal. Use a separate extracted copy because timings and numerical results may vary.

```sh
python3 -B metal_next/metal_api.py
python3 -B metal_next/packets.py
python3 -B metal_next/layer.py
python3 -B metal_next/audit.py
```

The [shader](layered.metal) assigns a 32-lane group to each packet. The [bridge](bridge.m) compiles it locally at runtime. This test uses the 688-byte payload plus its four-byte address and eight framing bytes, giving 5,600 input bits and 6,120 coded bits. An early exploratory run omitted those four address bytes when building the graph. The complete decoder rejected all packets in that run. We fixed the graph and repeated the measurements above, adding a size check against the actual reader. This prototype supports the tested packet graph. Layer 1 would need a different graph and a new check.

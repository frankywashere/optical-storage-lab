"""Paired ADC sensitivity study for periodic rows, one detector scan.

The conventional 95 MHz receiver and noise stay in all cases. We append the
reference-style AC path to its samples; this is a bandwidth sensitivity test,
not a hardware ADC model. The original calibration ladder retains DC access.
"""

import json
import multiprocessing as mp
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.signal import butter, freqs_zpk
import slow_read as s

VARIANTS = ("standard", "ac", "ac8", "ac8_with_dc", "ac8_retry")
SPEEDS = (s.SLOW, s.DEFAULT)
CASES = ("steady", "plus", "minus", "skew")


@lru_cache(None)
def transfer(rate, n):
    # The frequency arguments are in radians/second, using continuous filters.
    omega = 2 * np.pi * np.fft.rfftfreq(n, 1 / rate)
    high = 1j * omega / (1j * omega + 2 * np.pi * 20e3)
    z, p, k = butter(6, 2 * np.pi * 50e6, analog=True, output="zpk")
    low = freqs_zpk(z, p, k, worN=omega)[1]
    h = high * low
    h[-1] = h[-1].real  # Real periodic Nyquist component on this even grid.
    return h


def channels(d, trace):
    rate = 4 * d.read_speed * 1e9 / d.pitch
    ac = np.fft.irfft(np.fft.rfft(trace) * transfer(rate, trace.shape[1]), axis=-1)
    unit = 0.5 / 256
    q = (np.clip(np.floor((ac + 0.25) / unit), 0, 255) + 0.5) * unit - 0.25
    return (trace, ac, q, q + trace.mean(axis=1, keepdims=True)), int(
        np.sum((ac < -0.25) | (ac >= 0.25))
    )


def retry(d, reader, q):
    # Estimate relative baseline shifts from the darkest and brightest
    # observations of each row. Only the quantized waveform reaches this path.
    z = s.estimate(d, reader, q).reshape(s.NY, s.NX)
    ordered = np.sort(z, axis=1)
    center = 0.5 * (ordered[:, :15].mean(axis=1) + ordered[:, -15:].mean(axis=1))
    corrected = z + (center.mean() - center)[:, None]
    return s.codec.read(corrected.ravel())[0]


def run(job):
    m, v = job
    seed = 118000000 + m["id"] * 1000
    d = replace(
        s.config(m, 160.0, v, 0.02, fine=False, width=3.5), speed=v, read_speed=v
    )
    assert d.res == 8 and d.speed == d.read_speed == v
    p, rx, field = s.settings(d, m, seed, edge=0, counts=(1,), retarget=True)

    def record(marks, index, gain):
        mask = s.burned(d, field(index), p, marks, seed + index, gain)
        trace = next(s.scans(d, mask, seed + index, (1,)))
        return channels(d, trace)

    known = np.random.default_rng([seed, 77]).integers(0, 8, (s.NY, s.NX), dtype="u1")
    traces, training_clips = record(known, 1, 0.0)
    readers = [s.train(d, records=[(x, known)]) for x in traces]
    np.testing.assert_allclose(readers[0]["w"], rx[0]["w"], atol=1e-10)
    rows = []
    for i in range(12):
        payload = np.random.default_rng([seed, 214, i]).bytes(s.codec.B)
        states = s.codec.write(payload)
        for case in CASES:
            signals, clipped = record(states, i + 2, s.change(case, i))
            ans = [s.decode(d, r, x) for r, x in zip(readers, signals, strict=True)]
            ans.append(
                ans[2] if ans[2] is not None else retry(d, readers[2], signals[2])
            )
            results = [0 if a is None else 1 if a == payload else -1 for a in ans]
            rows.append(dict(i=i, case=case, clipped=clipped, results=results))
    return dict(
        model=m["id"],
        layer=m["layer"],
        seed=seed,
        speed=v,
        sample_MHz=4 * v * 1000 / d.pitch,
        training_clipped=training_clips,
        trials=rows,
    )


def main():
    with mp.get_context("spawn").Pool(2) as pool:
        rows = list(pool.imap(run, [(m, v) for v in SPEEDS for m in s.closest()]))
    summary = []
    for v in SPEEDS:
        for case in (*CASES, "all"):
            trials = [
                t
                for row in rows
                if row["speed"] == v
                for t in row["trials"]
                if case == "all" or t["case"] == case
            ]
            results = np.array([t["results"] for t in trials])
            summary.append(
                dict(
                    speed=v,
                    case=case,
                    total=len(trials),
                    exact=(results == 1).sum(axis=0).tolist(),
                    wrong=(results < 0).sum(axis=0).tolist(),
                    clipped=sum(t["clipped"] for t in trials),
                )
            )
            print(summary[-1])
    out = dict(
        variants=VARIANTS,
        coding="1 exact, 0 rejected, -1 incorrect accepted",
        pitch_nm=160,
        width_ns=3.5,
        power_rms=0.02,
        retarget=True,
        edge=0,
        scans=1,
        ladder_dc=True,
        highpass_Hz=20000,
        lowpass_Hz=50000000,
        lowpass_order=6,
        quantization_bits=8,
        range=[-0.25, 0.25],
        restoration="Oracle row mean from pre-filter detector trace",
        blind_retry="If ac8 fails, equalize midpoint of 15 lowest and 15 highest shade estimates in each row and retry on quantized data only.",
        summary=summary,
        runs=rows,
    )
    s.OUT.mkdir(exist_ok=True)
    (s.OUT / "adc.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

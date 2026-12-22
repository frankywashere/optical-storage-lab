"""An idealized direct 1 TB attempt, independent of the thermal codebook.

One perfect complex-valued mark per cell. The reader measures a full complex
field in a matched mode. No neighbouring tracks or aberrations. Joint Wiener
recovery across any number of sub-tick shifted reads, followed by both codes.
"""

import json
from pathlib import Path
import numpy as np
from medium import GB_TICK, NA, WL, T, V
from optics import Read
import packet
import denser_code as inner

DEGREE = 34
CUTOFF = 2 * NA / WL
TRAIN = 2048
LEVEL = np.linspace(-1, 1, 8) / np.sqrt(2)
GRAY = np.array([[(i ^ (i >> 1)) >> k & 1 for k in (2, 1, 0)] for i in range(8)])
VAR = 2 * np.mean(LEVEL**2)


def write(src):
    idx = np.argsort(GRAY @ np.array([4, 2, 1]))
    amps = LEVEL[idx[src.reshape(-1, 3) @ np.array([4, 2, 1])]]
    return amps[::2] + 1j * amps[1::2]


def transfer(freq):
    a = np.clip(np.abs(freq) / CUTOFF, 0.0, 1.0)
    return (2 / np.pi) * (np.arccos(a) - a * np.sqrt(1 - a * a))


def simulate(data, ticks, passes, seed, control=False):
    code = packet.encode(data)
    bits = inner.protect(code, DEGREE)
    known = np.random.default_rng(803).integers(0, 2, TRAIN * 6)
    states = write(np.r_[known, bits])
    # The clock is exact. Samples are the matched complex field, with
    # independent high-count Gaussian approximations to the shot noise.
    spacing = T * ticks
    n = len(states)
    frequencies = np.fft.fftfreq(n, spacing)
    rng = np.random.default_rng(seed)
    spectral = np.fft.fft(states)
    noise = 1 / (Read().electrons * ticks)
    denom = np.zeros(n)
    num = np.zeros(n, complex)
    for offset in ((np.arange(passes) + 0.5) / passes - 0.5) * spacing:
        # Continuous rectangular cells. Add all surviving sampled replicas.
        h = np.zeros(n, complex)
        aliases = int(np.ceil(CUTOFF * spacing + 0.5))
        for k in range(-aliases, aliases + 1):
            f = frequencies + k / spacing
            h += transfer(f) * np.sinc(f * spacing) * np.exp(2j * np.pi * f * offset)
        if control:
            h[:] = 1
        measured = np.fft.ifft(h * spectral)
        measured += np.sqrt(noise / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
        num += np.conj(h) * np.fft.fft(measured)
        denom += abs(h) ** 2
    z = np.fft.ifft(num / (denom + noise / VAR))
    # Learn global scale and residual RMS from the known pilot only.
    scale = (
        np.vdot(states[:TRAIN], z[:TRAIN]).real
        / np.vdot(states[:TRAIN], states[:TRAIN]).real
    )
    z = z / scale
    variance = np.mean(abs(z[:TRAIN] - states[:TRAIN]) ** 2) / 2
    coords = np.column_stack([z[TRAIN:].real, z[TRAIN:].imag]).ravel()
    dist = (coords[:, None] - LEVEL[None, :]) ** 2
    llr = np.stack(
        [
            (dist[:, col == 1].min(axis=1) - dist[:, col == 0].min(axis=1))
            / (2 * variance)
            for col in GRAY.T
        ],
        axis=1,
    )
    llr = np.clip(llr.ravel(), -16, 16)
    decisions = inner.repair(llr, DEGREE)[: len(code)]
    try:
        out = packet.decode(decisions)
    except ValueError:
        out = None
    net = 8 * len(data) / (n * ticks)
    return dict(
        ticks=ticks,
        passes=passes,
        seed=seed,
        bypass_optics=control,
        bytes=len(data),
        net_bits_per_tick=net,
        attempted_GB=net * GB_TICK,
        attempted_MBps=net * V / T * 1e3 / (8 * passes),
        fraction_frequency_bins_lost=float(np.mean(denom <= 1e-24)),
        ber_percent=round(float(np.mean((llr < 0) != bits)) * 100, 3),
        after_inner=int(np.count_nonzero(decisions != code)),
        exact=data == out,
    )


def main():
    target = Path(__file__).parent / "next_results"
    target.mkdir(exist_ok=True)
    rows = []
    for seed in [6149, 6481, 6501]:
        payload = np.random.default_rng([90014, seed]).bytes(32768)
        rows.append(simulate(payload, 1, 1, seed, True))
        for ticks in [1, 2, 3]:
            for passes in [1, 2, 4]:
                rows.append(simulate(payload, ticks, passes, seed))
    out = dict(
        cutoff_cycles_per_micron=1000 * CUTOFF,
        nyquist=1000 / (2 * T),
        proj_one_bit_per_tick=GB_TICK,
        raw_bits_per_symbol=6,
        rows=rows,
    )
    (target / "density.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for r in rows[:10]:
        print(
            r["ticks"],
            r["passes"],
            r["exact"],
            round(r["attempted_GB"], 2),
            r["ber_percent"],
        )


if __name__ == "__main__":
    main()

"""Conditional 500 GB readback with an invented complex-valued writer.

The writer selects a point on a perfect 8 x 8 complex reflection grid at
any requested spacing. This model contains no BD-R chemistry or write optics.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import density_challenge as bench
import packet
from medium import AREA, PITCH, T, V, WL, NA
from next_lab import payload
from optics import Read
from upgrade_check import B, SEEDS

OUTPUT = Path(__file__).parent / "bdxl500_results" / "ideal500.json"
TARGET = 500.0
PILOTS = np.random.default_rng(803).integers(0, 2, bench.TRAIN * 6)


@lru_cache(maxsize=4)
def fixture(seed):
    data = payload(seed, B)
    code = packet.encode(data)
    bits = bench.inner.protect(code, bench.DEGREE)
    states = bench.write(np.r_[PILOTS, bits])
    return data, code, bits, states


def overlap(d, a, b):
    """Area shared by two circles, with centre separation d."""
    area = np.where(d <= abs(a - b), np.pi * min(a, b) ** 2, 0.0)
    partial = (d > abs(a - b)) & (d < a + b)
    s = d[partial]
    x = (s * s + a * a - b * b) / (2 * s)
    y = s - x
    area[partial] = (
        a * a * np.arccos(np.clip(x / a, -1, 1))
        + b * b * np.arccos(np.clip(y / b, -1, 1))
        - s * np.sqrt(np.maximum(0, a * a - x * x))
    )
    return area


def transfer(freq, hole):
    """Normalized overlap for identical annuli on illumination and collection."""
    if hole == 0:
        return bench.transfer(freq)
    d = np.abs(freq) * WL / NA
    return (overlap(d, 1, 1) - 2 * overlap(d, 1, hole) + overlap(d, hole, hole)) / (
        np.pi * (1 - hole**2)
    )


def response(n, spacing, hole):
    f = np.fft.fftfreq(n, spacing)
    h = np.zeros_like(f)
    aliases = int(np.ceil(bench.CUTOFF * spacing + 0.5))
    for k in range(-aliases, aliases + 1):
        fq = f + k / spacing
        h += transfer(fq, hole) * np.sinc(fq * spacing)
    return h


def single_axis(bits, mode, arc=360.0):
    """One-variable controls with exactly 64 levels and cyclic Gray phase."""
    idx = np.arange(64)
    labels = (idx ^ (idx >> 1))[:, None] >> np.arange(5, -1, -1) & 1
    if mode == "amplitude":
        points = idx / 63
    elif mode == "phase":
        points = np.exp(1j * np.deg2rad(arc) * idx / 64)
    else:
        raise ValueError(mode)
    table = np.argsort(idx ^ (idx >> 1))
    values = np.packbits(np.r_[PILOTS, bits].reshape(-1, 6), axis=1).ravel() >> 2
    return points[table[values]], points, labels


def recover(seed, h, noise, mode, arc, jitter):
    """Exact Wiener and soft-decision chain of the single-pass reference."""
    data, code, bits, states = fixture(seed)
    if mode != "grid":
        states, points, labels = single_axis(bits, mode, arc)
    n = len(states)
    rng = np.random.default_rng(seed)
    offset = np.mean(points) if mode != "grid" else 0.0
    written = states
    if jitter:
        theta = np.random.default_rng([728, seed]).normal(0.0, np.deg2rad(jitter), n)
        written = states * np.exp(1j * theta)
    obs = np.fft.ifft(h * np.fft.fft(written - offset))
    states = states - offset
    obs += np.sqrt(noise / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    pilot = states[: bench.TRAIN]
    prior_power = bench.VAR if mode == "grid" else np.mean(abs(points - offset) ** 2)
    z = np.fft.ifft(h * np.fft.fft(obs) / (h**2 + noise / prior_power))
    z /= np.vdot(pilot, z[: bench.TRAIN]).real / np.vdot(pilot, pilot).real
    variance = np.mean(abs(z[: bench.TRAIN] - pilot) ** 2) / 2
    values = z[bench.TRAIN :]
    if mode == "grid":
        coords = np.column_stack([values.real, values.imag]).ravel()
        dist = (coords[:, None] - bench.LEVEL[None, :]) ** 2
        labels = bench.GRAY
    else:
        dist = abs(values[:, None] + offset - points[None, :]) ** 2
    llr = (
        np.stack(
            [
                (dist[:, c == 1].min(axis=1) - dist[:, c == 0].min(axis=1))
                / (2 * variance)
                for c in labels.T
            ],
            axis=1,
        )
        .ravel()
        .clip(-16, 16)
    )
    decisions = bench.inner.repair(llr, bench.DEGREE)[: len(code)]
    try:
        out = packet.decode(decisions)
    except ValueError:
        out = None
    return dict(
        seed=seed,
        bits=len(bits),
        raw_errors=int(np.count_nonzero((llr < 0) != bits)),
        after_inner=int(np.count_nonzero(decisions != code)),
        exact=out == data,
    )


def attempt(
    layers,
    fraction=1.0,
    swing=1.0,
    hole=0.0,
    slow=False,
    seeds=SEEDS,
    mode="grid",
    arc=360.0,
    jitter=0.0,
):
    """Power fixed before any mask. A known constant field offset is removed."""
    n = len(fixture(seeds[0])[-1])
    path = layers * AREA * 1e12 / PITCH * fraction
    pitch = path * B / (TARGET * 1e9 * n)
    speed = 10 * 1e-3 * n * pitch / B if slow else V
    mbps = speed * B / (n * pitch) * 1e3
    h = response(n, pitch, hole)
    # If r = (1-swing) + swing * state, the receiver can exactly subtract the
    # offset. Dividing by swing then increases noise variance by 1/swing^2.
    electrons = Read().electrons * pitch / T * V / speed * (1 - hole**2)
    noise = 1 / (electrons * swing**2)
    files = [recover(seed, h, noise, mode, arc, jitter) for seed in seeds]
    return dict(
        mode=mode,
        phase_arc_deg=arc if mode == "phase" else None,
        phase_jitter_deg=jitter,
        layers=layers,
        area_fraction=fraction,
        path_km=path / 1e12,
        pitch_nm=pitch,
        symbols_per_file=n,
        net_target_GB=TARGET,
        projected_MBps=mbps,
        speed_m_per_s=speed,
        hole_radius=hole,
        swing=swing,
        blank_electrons=electrons,
        nyquist_per_um=500 / pitch,
        lost_bins_pct=100 * float(np.mean(abs(h) <= 1e-12)),
        raw_BER_pct=100
        * sum(r["raw_errors"] for r in files)
        / sum(r["bits"] for r in files),
        exact=sum(r["exact"] for r in files),
        tested=len(files),
        files=files,
    )


def main():
    cases = []
    for layers in (4, 3):
        for opts in ({}, dict(hole=0.7), dict(slow=True)):
            cases.append(attempt(layers, **opts))
    for swing in (0.5, 0.25, 0.125):
        for opts in ({}, dict(hole=0.7), dict(slow=True)):
            cases.append(attempt(4, swing=swing, **opts))
    for fraction in (0.98, 0.96, 0.94, 0.90):
        for opts in ({}, dict(slow=True)):
            cases.append(attempt(4, fraction=fraction, **opts))
    for mode in ("amplitude", "phase"):
        for opts in ({}, dict(slow=True), dict(slow=True, hole=0.7)):
            cases.append(attempt(4, mode=mode, **opts))
    for opts in (
        dict(jitter=0.5),
        dict(jitter=1),
        dict(jitter=1.5),
        dict(jitter=2),
        dict(arc=180),
        dict(arc=90),
        dict(arc=45),
        dict(arc=180, jitter=0.5),
        dict(fraction=0.96),
    ):
        cases.append(attempt(4, mode="phase", slow=True, **opts))
    result = dict(
        test="Invented 64 complex reflection states. No write physics.",
        bytes_per_file=B,
        wavelength_nm=WL,
        NA=NA,
        pitch_across_tracks_nm=PITCH,
        cutoff_per_um=bench.CUTOFF * 1e3,
        cases=cases,
    )
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for x in cases:
        print(
            x["mode"],
            x["phase_arc_deg"],
            x["phase_jitter_deg"],
            *(
                round(x[k], 5)
                for k in [
                    "layers",
                    "area_fraction",
                    "swing",
                    "hole_radius",
                    "projected_MBps",
                    "pitch_nm",
                    "lost_bins_pct",
                    "raw_BER_pct",
                    "exact",
                ]
            ),
        )


if __name__ == "__main__":
    main()

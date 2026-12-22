"""Depth addressing on four-layer BD-R and a deliberately different ideal medium.

This channel counts *only additional* storage between the four nominal films.
It is an optical what-if, not the thermal channel in medium.py or a disc test.
"""

import json
from pathlib import Path
from math import ceil
import numpy as np
from medium import T, V, PITCH, WL, NA, GB_TICK
import packet

DEPTHS = np.array([53.5, 65.0, 84.5, 100.0])  # micrometres, light incident from z = 0
N = 1.60  # equivalent nominal refractive index, ISO 30191
SIGMA = 0.514 * WL / 1e3 / NA / 2.35482
ZR = np.pi * N * (2 * SIGMA) ** 2 / (WL / 1e3)
SHAPE = (40, 51)  # one 2040-bit RS word per new plane
PAYLOAD = 211
EFF = PAYLOAD * 8 / np.prod(SHAPE)
PEAK_COUNTS = 1200.0  # per all-bright cell, hypothetical detector budget
BG = 50.0
SEED = 61125


def place(count):
    """Maximize minimum axial separation across the three gaps."""
    L = np.diff(DEPTHS)

    def candidate(i, j):
        a = np.array([i, j, count + 3 - i - j])
        return (float(np.min(L / a)), tuple(map(int, a)))

    spacing, intervals = max(
        candidate(i, j) for i in range(1, count + 2) for j in range(1, count + 3 - i)
    )
    z = np.concatenate(
        [
            np.linspace(a, b, k + 1)[1:-1]
            for a, b, k in zip(DEPTHS, DEPTHS[1:], intervals)
        ]
    )
    assert len(z) == count
    return z, spacing, intervals


def kernel(z, ticks, order, continuous=True, steps=186, dr=0.0125):
    """Analytically convolve Gaussian write and confocal read spots in x,y.

    At defocus dz an exposure contributes R^-order exp(-order*r^2/(2*sigma^2*R)).
    R = 1+(dz/zR)^2. Sum over equally spaced material slices before sampling
    on the bit lattice. Ignore attenuation, reflected ghosts and aberration.
    """
    dx, dy = ticks * T / 1e3, PITCH / 1e3
    if continuous:
        u = DEPTHS[0] + (np.arange(steps) + 0.5) * (DEPTHS[-1] - DEPTHS[0]) / steps
    else:
        u = z
    R = 1 + ((z[:, None] - u[None, :]) / ZR) ** 2
    # Overall constants (e.g. dx, dy, du) cancel under DC normalization.
    # 2D Fourier transform of a Gaussian of variance sigma^2*R/p times R^-p.
    radii = np.arange(0, 12.0 + dr, dr)

    def otf(p):
        return R[None, :, :] ** (1 - p) * np.exp(
            (-2 * np.pi**2 * SIGMA**2 / p) * (radii[:, None, None] ** 2) * R[None, :, :]
        )

    read = otf(2)
    write = read if order == 2 else otf(order)
    # Build a radial lookup of the optical transfer matrix for each depth pair.
    with np.errstate(all="ignore"):
        radial = read @ write.swapaxes(-1, -2)
    assert np.isfinite(radial).all()
    # Sum replicas after convolution. H beyond 12 cycles/um is < 1e-12.
    y = np.fft.fftfreq(SHAPE[0])
    x = np.fft.rfftfreq(SHAPE[1])
    weights = np.zeros((len(y) * len(x), len(radii)))
    for ky in range(-4, 5):
        for kx in range(-4, 5):
            w = np.hypot((y[:, None] + ky) / dy, (x[None, :] + kx) / dx).ravel() / dr
            rows = np.where(w < len(radii) - 1)[0]
            lo = w[rows].astype(int)
            frac = w[rows] - lo
            weights[rows, lo] += 1 - frac
            weights[rows, lo + 1] += frac
    from scipy.sparse import csr_matrix

    K = (csr_matrix(weights) @ radial.reshape(len(radii), -1)).reshape(
        len(y), len(x), len(z), len(z)
    )
    return K / K[0, 0].sum(axis=1)[None, None, :, None]


def score(pred, truth, raw):
    n_ok = 0
    for sample, payload in zip(pred, raw):
        try:
            n_ok += int(packet.decode(sample.ravel()) == payload)
        except ValueError:
            pass
    return dict(
        exact_files=n_ok,
        files=len(raw),
        bit_errors=int(np.count_nonzero(pred != truth)),
        raw_ber=float(np.mean(pred != truth)),
    )


def simulate(
    count, ticks, p, seed=SEED, counts=PEAK_COUNTS, continuous=True, refined=False
):
    """p=0 forbids any written change. Positive p assumes a new active material."""
    rng = np.random.default_rng(seed)
    raw = [rng.bytes(PAYLOAD) for _ in range(count)]
    bits = np.stack([packet.encode(data) for data in raw]).reshape(count, *SHAPE)
    z, spacing, intervals = place(count)
    # Confocal read of an emissive material, ideal matched excitation and return.
    # The full DC row sum maps an all-ones stack to unity at each focus.
    if p:
        K = kernel(
            z,
            ticks,
            p,
            continuous=continuous,
            steps=372 if refined else 186,
            dr=0.00625 if refined else 0.0125,
        )
        spectra = np.fft.rfft2(bits, axes=(1, 2)).transpose(1, 2, 0)
        detector = np.einsum("...ij,...j->...i", K, spectra)
        expected = np.fft.irfft2(detector.transpose(2, 0, 1), s=SHAPE, axes=(-2, -1))
        assert expected.min() > -1e-8 and expected.max() < 1.0000001
    else:
        # No localized material change in the spacer. No symbol reaches readout.
        expected = np.zeros_like(bits, dtype=float)
    shot = (rng.poisson(BG + counts * np.clip(expected, 0, 1)) - BG) / counts
    # Analytical linear MMSE inversion uses the known channel, shot noise
    # variance at mid-gray, and fair input prior. No payload goes into the fit.
    spec = np.fft.rfft2(shot - 0.5, axes=(1, 2)).transpose(1, 2, 0)
    if p:
        Kt = K.swapaxes(-1, -2)
        noise = 4 * (0.5 * counts + BG) / counts**2
        lhs = np.einsum("...ij,...jk->...ik", Kt, K, optimize=False) + noise * np.eye(
            count
        )
        rhs = np.einsum("...ij,...j->...i", Kt, spec)
        est = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        restored = np.fft.irfft2(est.transpose(2, 0, 1), s=SHAPE, axes=(-2, -1)) > 0
    else:
        # A matched zero-signal receiver has no preference. Take the same
        # hard decisions as the direct channel, which is all zero here.
        restored = shot > 0.5
    return dict(
        order=p,
        continuous=continuous,
        refined=refined,
        ticks=ticks,
        added_planes=count,
        min_pitch_um=spacing,
        intervals=intervals,
        seed=seed,
        bright_counts=counts,
        direct=score(shot > 0.5, bits, raw),
        calibrated=score(restored, bits, raw),
        detector_std_before_noise=float(np.std(expected)),
    )


def requirements(ticks):
    plane = GB_TICK / 4 * EFF / ticks
    count = ceil((1000.0 - 128) / plane)
    return dict(
        ticks=ticks,
        spacing_nm=ticks * T,
        plane_gb=plane,
        added_planes=count,
        min_pitch_um=place(count)[1],
        target_gb=128 + count * plane,
        ideal_clock_MB_s=EFF * V / T * 1e3 / (8 * ticks),
    )


def run():
    # Compare against the previous 32 KiB run at its reported projected density.
    dense_per_plane = 164.193 / 4.0
    n_dense = ceil(1000 / dense_per_plane)
    req = [requirements(ticks) for ticks in [2, 3, 5]]
    result = dict(
        assumptions=dict(
            depth_um=DEPTHS.tolist(),
            sigma_um=SIGMA,
            rayleigh_length_um=ZR,
            index=N,
            dark_counts=BG,
            packet_bytes=PAYLOAD,
        ),
        reflective_extra_planes=int(sum(np.floor(np.diff(DEPTHS) / 10) - 1)),
        old_density_case=dict(
            assumed_GB_per_plane=dense_per_plane,
            total_planes=n_dense,
            added_planes=n_dense - 4,
            min_pitch_um=place(n_dense - 4)[1],
            intervals=place(n_dense - 4)[2],
        ),
        binary_cases=req,
        trials=[simulate(n_dense - 4, 5, 0), simulate(n_dense - 4, 5, 2)],
    )
    for q in req:
        n, t = q["added_planes"], q["ticks"]
        for p in (0, 1, 2):
            result["trials"].append(simulate(n, t, p))
        if t == 2:
            result["trials"].append(simulate(n, t, 2, counts=1200, continuous=False))
            result["trials"].append(simulate(n, t, 2, counts=1200, refined=True))
            result["trials"].append(simulate(n, t, 2, counts=12000))
            result["trials"].append(simulate(n, t, 2, counts=120000))
    return result


if __name__ == "__main__":
    out = Path(__file__).parent / "next_results" / "depth.json"
    out.parent.mkdir(exist_ok=True)
    rows = run()
    out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(rows["binary_cases"])
    for row in rows["trials"]:
        print(
            row["ticks"],
            row["added_planes"],
            row["order"],
            row["bright_counts"],
            row["calibrated"],
        )

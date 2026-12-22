"""Linear transfer of one groove row plus one land row for the 4-layer study.
No material assumptions, no decoder. Requires only numpy. Distances in nm.
"""

from pathlib import Path
import math, csv
import numpy as np

HERE = Path(__file__).resolve().parent
Q = 160.0
NA = 0.85
LAMBDA = 405.0
FC = 2 * NA / LAMBDA
Y, X = 12, 170
PATCH = X * Y
AREA = math.pi * (58**2 - 24**2) * 1e12
PITCHES = (
    120,
    125,
    130,
    135,
    136,
    140,
    142,
    143,
    145,
    150,
    154,
    155,
    160,
    165,
    170,
    175,
    178,
    179,
    180,
    185,
    190,
    195,
    200,
    210,
    220,
    230,
    240,
    250,
    260,
    280,
    300,
)


def radial(p, stagger):
    assert 0 < p <= 2 * Q
    return 0.5 / p + p / (8 * Q**2) if stagger else math.hypot(0.5 / p, 0.5 / Q)


def onset(stagger):
    return (
        4 * Q**2 * FC - 2 * Q * math.sqrt(4 * Q**2 * FC**2 - 1)
        if stagger
        else 0.5 / math.sqrt(FC**2 - (0.5 / Q) ** 2)
    )


def mtf(f):
    z = np.clip(f / FC, 0, 1)
    return (2 / math.pi) * (np.arccos(z) - z * np.sqrt(1 - z**2))


def fullgb(p, payload):
    return math.floor(AREA / (Q * p * PATCH * 125)) * 120 * payload * 4 / 1e9


def allowed(payload):
    # Max pitch at least 500 GB after final incomplete groups.
    return AREA / (Q * PATCH * 125 * math.ceil(500e9 / (payload * 120 * 4)))


def finite(p, factor):
    # Reproduce the optics at a set of reciprocal lattice points in
    # drive_channel.pupil, optionally integrating over a bigger aperture grid.
    # Spatial sampling of 4 per site is ample at p<=300 for this cutoff.
    h, w = Y * factor * 4, X * factor * 4
    f = np.hypot(np.fft.fftfreq(h, Q / 4)[:, None], np.fft.fftfreq(w, p / 4))
    disk = f <= FC / 2
    psf = abs(np.fft.ifft2(disk)) ** 2
    return np.fft.fft2(psf / psf.sum()).real[::factor, ::factor]


def gains(p, stagger, realized=None):
    # Each discrete input Fourier mode on this torus gives a family of optical
    # harmonics (u+a,v+b-a/2), in cycles per x site / y site. Four samples
    # along x separate all relevant values of a. One sample at each row
    # centre combines the radial aliases (same a, different b) coherently.
    u = np.fft.fftfreq(X)[None, :]
    v = np.fft.fftfreq(Y)[:, None]
    g2 = np.zeros((Y, X))
    for a in (-1, 0, 1):
        g = np.zeros_like(g2)
        for b in (-1, 0, 1):
            x = u + a
            y = v + b - a * int(stagger) * 0.5
            if realized is None:
                g += mtf(np.hypot(x / p, y / Q))
            else:
                g += realized[np.rint(y * Y).astype(int), np.rint(x * X).astype(int)]
        g2 += g**2
    return np.sqrt(g2)


def explicit(p, stagger):
    # Direct convolution of two circles at (0,0) and (p/2,q), a 2-input
    # 8-output polyphase representation. Its Fourier 8x2 singular values
    # should match the independent alias sum. Reference signals are unit
    # impulses in the object field, with 4x along-track oversampling.
    s = 4
    h, w = Y * s, X * s
    f = np.hypot(np.fft.fftfreq(h, Q / s)[:, None], np.fft.fftfreq(w, p / s))
    base = np.fft.ifft2(mtf(f)).real[::s] * s * s
    scans = np.stack([base, np.roll(base, (1, stagger * 2), (0, 1))])
    if stagger:
        scans[:, 1::2] = np.roll(scans[:, 1::2], -2, -1)
    scans = (
        scans.reshape(2, Y // 2, 2, X, 4)
        .transpose(1, 3, 2, 4, 0)
        .reshape(Y // 2, X, 8, 2)
    )
    h = np.fft.fft2(scans, axes=(0, 1))
    return np.linalg.svd(h, compute_uv=False).reshape(-1) / 2


def row(p, stagger, sampled):
    g = gains(p, stagger)
    gg = gains(p, stagger, sampled)
    test = explicit(p, stagger)
    assert np.allclose(np.sort(g.ravel()), np.sort(test), rtol=1.0e-10, atol=1e-12)
    assert abs(g[0, 0] - 1) < 1e-10 or (not stagger and p >= 1 / FC)
    return dict(
        pitch_nm=p,
        layout="staggered" if stagger else "aligned",
        full_gb_660=fullgb(p, 660),
        edge_cycles_per_um=1000 * radial(p, stagger),
        lost_analytic=int(np.count_nonzero(g < 1.0e-10)),
        under_one_pct=int(np.count_nonzero(g < 0.01)),
        under_five_pct=int(np.count_nonzero(g < 0.05)),
        minimum_gain=g.min(),
        tenth_percentile=np.quantile(g, 0.1),
        mean_square_gain=np.mean(g * g),
        lost_sampled=int(np.count_nonzero(gg < 1.0e-10)),
        minimum_sampled_gain=gg.min(),
        max_gap=np.max(abs(g - gg)),
    )


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    print("Cutoff in cycles per micrometre", 1000 * FC)
    for st in (False, True):
        p = onset(st)
        assert abs(radial(p, st) - FC) < 1e-14
        print("staggered?", st, "pitch at cutoff", p, "GB at 660B", fullgb(p, 660))
    rows = []
    for p in PITCHES:
        samp = finite(p, 1)
        for st in [False, True]:
            r = row(p, st, samp)
            rows.append(r)
            if p in (136, 140, 143, 145, 150, 154, 160, 170, 180, 190, 200, 220, 240):
                print(
                    p,
                    st,
                    round(r["full_gb_660"], 1),
                    r["lost_analytic"],
                    r["under_five_pct"],
                    round(r["minimum_gain"], 6),
                    r["lost_sampled"],
                    round(r["minimum_sampled_gain"], 6),
                )
    save("modes.csv", rows)
    rows = []
    for byte in (
        385,
        425,
        465,
        505,
        545,
        585,
        620,
        645,
        660,
        680,
        690,
        693,
        695,
        700,
        710,
        720,
        730,
        740,
        750,
        757,
    ):
        p = allowed(byte)
        g = gains(p, True)
        rows.append(
            dict(
                payload_bytes=byte,
                ldpc_rate=(byte + 8) / 765,
                max_pitch_for_500=p,
                worst_cycles_um_staggered=radial(p, True) * 1000,
                lost_analytic=int(np.count_nonzero(g < 1e-10)),
                minimum_gain=g.min(),
                under_one_pct=int(np.count_nonzero(g < 0.01)),
                under_five_pct=int(np.count_nonzero(g < 0.05)),
            )
        )
    save("target500.csv", rows)

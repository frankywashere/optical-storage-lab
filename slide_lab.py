"""3D bleaching experiment on a hypothetical homogeneous slide.

Distances in micrometres. Simulator constants are assumptions, not a material
specification. Model a family of responses including plain dose reciprocity.
"""

from pathlib import Path
import math
import json
import numpy as np
from scipy.fft import fft2, rfft2, irfft2, rfftfreq, fftfreq
import packet

OUT = Path(__file__).parent / "slide_results"
LAMBDA = 0.405
NA = 0.85
INDEX = 1.50
SIGMA = 0.514 * LAMBDA / NA / 2.35482
ZR = np.pi * INDEX * (2 * SIGMA) ** 2 / LAMBDA
SHAPE = (40, 51)
SIZE = 211
PITCH = 0.4
D = math.log(2)
SEEDS = (142602, 321409, 551278)
COUNTS = (1200, 1289, 2400, 4800, 8000, 12000, 120000)
BG = 50


def loss(pages=23, gap=20.0, pitch=PITCH, order=1.0, dose=D, fill=0.5):
    # Translation-averaged exposure of the middle plane due to OTHER pages.
    # R is the expansion in beam area. Each mark contributes less in proportion
    # to R**(-order), but the number that can reach this point grows as R.
    j = np.arange(pages) - pages // 2
    R = 1.0 + (j[j != 0] * gap / ZR) ** 2
    k = fill * 2 * np.pi * SIGMA**2 / (order * pitch**2) * np.sum(R ** (1 - order))
    best = np.log1p(1 / k) if k else None
    return dict(
        planes=pages,
        gap_um=gap,
        pitch_um=pitch,
        order=order,
        fill=fill,
        dose=dose,
        one_off_target_dot_fade=-np.expm1(-dose * (1 + (gap / ZR) ** 2) ** (-order)),
        background_factor=k,
        remaining=np.exp(-k * dose),
        focal_difference=np.exp(-k * dose) * (-np.expm1(-dose)),
        max_contrast_dose=best,
        max_focal_difference=np.exp(-k * best) * (-np.expm1(-best)) if k else 1.0,
    )


def geometry(pitch=0.4, gap=20, xy_mm=(25, 75), depth_um=1000, eff=0.75):
    cells = math.floor(1e3 * xy_mm[0] / pitch) * math.floor(1e3 * xy_mm[1] / pitch)
    layer_gb = cells * eff / 8e9
    needed = math.ceil(1000 / layer_gb)
    return dict(
        example_mm=[*xy_mm, depth_um / 1000],
        pitch_um=pitch,
        gap_um=gap,
        net_fraction=eff,
        planes=math.floor(depth_um / gap),
        net_gb=layer_gb * math.floor(depth_um / gap),
        net_gb_per_plane=layer_gb,
        planes_for_tb=needed,
        max_gap_um_for_tb=depth_um / needed,
        site_ns_at_10MBs=eff / 8e7 * 1e9,
    )


def pages_for(n, seed):
    # Keep the central payload and all common neighbours identical across tests.
    offsets = np.arange(n) - n // 2
    data = [np.random.default_rng([seed, int(i) + 10000]).bytes(SIZE) for i in offsets]
    return np.stack([packet.encode(d).reshape(SHAPE) for d in data]), data[n // 2]


def read_image(bits, gap=20.0, order=1.0, dose=D, pitch=PITCH, sub=4, steps=96):
    """Fluorescence remaining at each bit position for one central confocal scan.

    Periodically tiled XY. A written 1 bleaches an initially bright volume.
    Convolve each plane with a unit-peak Gaussian intensity raised to 'order'.
    Exponentiate accumulated log dose in the polymer before confocal integration.
    Axial read weight for a uniform dye is proportional to 1/R. tan(theta)=z/zR
    makes it flat, so midpoint quadrature in theta includes broad axial tails.
    """
    n, ny, nx = bits.shape
    sy, sx = ny * sub, nx * sub
    f2 = (
        fftfreq(sy, pitch / sub)[:, None] ** 2 + rfftfreq(sx, pitch / sub)[None, :] ** 2
    )
    c = 2 * np.pi**2 * SIGMA**2 * f2
    # Upsampled lattice of point exposures. Transform once per written plane.
    # The spectrum of the zero-inserted grid repeats every ny,nx coefficients.
    fields = fft2(bits)
    rows = np.arange(sy) % ny
    cols = np.arange(sx // 2 + 1) % nx

    def spectrum(R):
        # Compute only frequencies where the Gaussian exceeds exp(-32).
        # The box for each group contains the entire relevant disk.
        weight = area * R ** (1 - order)
        light = np.zeros(c.shape, complex)
        light[0, 0] = np.sum(weight * fields[:, 0, 0])
        max_f = np.sqrt(32 * order / (2 * np.pi**2 * SIGMA**2 * R))
        previous = 0.0
        for f in (
            min(1 / (ny * pitch), 1 / (nx * pitch)) * 0.999,
            0.15,
            0.5,
            1.8,
            np.inf,
        ):
            planes = np.where((max_f > previous) & (max_f <= f))[0]
            previous = f
            if not len(planes):
                continue
            yr = np.where(abs(fftfreq(sy, pitch / sub)) <= f)[0]
            xr = np.where(rfftfreq(sx, pitch / sub) <= f)[0]
            if len(yr) == len(xr) == 1:
                continue
            ii = np.ix_(yr, xr)
            h = (
                np.exp((-R[planes, None, None] / order) * c[ii])
                * weight[planes, None, None]
            )
            h[:, 0, 0] = 0.0
            light[ii] += np.einsum(
                "ijk,ijk->jk", fields[np.ix_(planes, rows[yr], cols[xr])], h
            )
        return light

    z = (np.arange(n) - n // 2) * gap
    read = np.zeros((sy, sx // 2 + 1), complex)
    theta_max = np.arctan(n * gap / 2 / ZR)
    # Integrated area divided by pixel area, before the defocus correction.
    area = 2 * np.pi * SIGMA**2 * sub**2 / (pitch**2 * order)
    for t in (np.arange(steps) + 0.5) * 2 * theta_max / steps - theta_max:
        u = ZR * np.tan(t)
        R = 1.0 + ((z - u) / ZR) ** 2
        light = spectrum(R)
        deposited = irfft2(light, s=(sy, sx))
        left = np.exp(-dose * np.maximum(deposited, 0))
        # Matched confocal excitation and collection with infinitesimal pinhole.
        read += rfft2(left) * np.exp(-0.5 * c * (1 + (u / ZR) ** 2))
    return irfft2(read / steps, s=(sy, sx))[::sub, ::sub]


def classify(counts):
    # Equal-frequency binary prior. No original file or bit labels for tuning.
    return (counts < counts.mean()).astype(np.uint8)


def trial(n, gap, p, dose, seed, sub=4, steps=96):
    bits, original = pages_for(n, seed)
    image = read_image(bits, gap, p, dose, sub=sub, steps=steps)
    center = bits[n // 2]
    by_counts = []
    for counts in COUNTS:
        obs = np.random.default_rng([seed, counts]).poisson(BG + counts * image)
        rebuilt = classify(obs)
        try:
            ok = packet.decode(rebuilt.ravel()) == original
        except ValueError:
            ok = False
        by_counts.append(
            dict(
                counts=counts, raw_ber=float(np.mean(rebuilt != center)), exact=bool(ok)
            )
        )
    return dict(
        planes=n,
        gap_um=gap,
        order=p,
        dose=dose,
        seed=seed,
        sub=sub,
        steps=steps,
        unmarked_mean=float(image[center == 0].mean()),
        marked_mean=float(image[center == 1].mean()),
        readings=by_counts,
    )


def run():
    OUT.mkdir(exist_ok=True)
    rows = []
    for n, gap, p in [
        (911, 1, 1),
        (911, 1, 1.5),
        (911, 1, 2),
        (1, 20, 1),
        (5, 20, 1),
        (11, 20, 1),
        (23, 20, 1),
        (51, 20, 1),
        (23, 20, 2),
        (51, 20, 2),
        (23, 2, 1),
        (23, 2, 2),
        (51, 1, 2),
    ]:
        doses = [D]
        if p == 1 and n in (23, 51, 911) and gap in (20, 1):
            doses.append(loss(n, gap, order=p)["max_contrast_dose"])
        for dose in doses:
            batch = [trial(n, gap, p, dose, seed) for seed in SEEDS]
            rows += batch
            print(
                n,
                gap,
                p,
                round(dose, 3),
                round(batch[0]["unmarked_mean"], 5),
                round(batch[0]["marked_mean"], 5),
                [
                    sum(b["readings"][j]["exact"] for b in batch)
                    for j in range(len(COUNTS))
                ],
                flush=True,
            )
    fine = [
        trial(n, gap, p, D, SEEDS[0], sub=6, steps=288)
        for n, gap, p in [(23, 20, 1), (23, 20, 2), (51, 1, 2), (911, 1, 2)]
    ]
    result = dict(
        model="hypothetical bulk response, periodic square grid, read central file only",
        lambda_um=LAMBDA,
        na=NA,
        n=INDEX,
        sigma_um=SIGMA,
        zr_um=ZR,
        pitch_um=PITCH,
        full_brightness_counts=COUNTS,
        background_counts=BG,
        payload_bytes=SIZE,
        frame_shape=SHAPE,
        geometry=[
            geometry(x, z) for x, z in [(0.4, 20), (0.4, 2), (0.4, 1), (1, 20), (2, 20)]
        ],
        uniform_dose=[
            loss(n, gap, order=p)
            for gap in (1.0, 2.0, 20.0)
            for n in (1, 5, 11, 23, 51, 911)
            for p in (1.0, 1.5, 2.0)
        ],
        trials=rows,
        refined=fine,
    )
    (OUT / "study.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()

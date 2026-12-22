"""Couple all-plane attenuation, write spill, read counts and accumulated wear.

Hypothetical one- and two-power fading terms. No Chroma constants or prices
are inferred. Distances are micrometres, optical powers are mW at the slab.
"""

import json
import numpy as np
from scipy.optimize import brentq
import slide_heads as heads
import slide_lab as lab
import slide_photons as photons

SCANS = 100
LOSS = 0.10
CAP = 100.0  # illustrative incident optical power ceiling per lane
FLOOR = 8000


def kernel(n, exponent):
    """Lattice sum over one entire 400 nm plane at each 1 µm depth offset."""
    r = 1 + (np.arange(n) / lab.ZR) ** 2
    a = exponent * lab.PITCH**2 / (2 * lab.SIGMA**2 * r)
    # Poisson summation for a broad beam, direct sum for a narrow one.
    terms = np.maximum(a, np.pi**2 / a)[:, None] * np.arange(1, 9) ** 2
    xy = (1 + 2 * np.exp(-terms).sum(axis=1)) ** 2
    return xy * np.maximum(1, np.pi / a) * r ** (-exponent)


def slab():
    b = photons.budget()
    n = b["thickness_um"]
    mu = b["best_mu_per_um"]
    z = np.arange(n) + 0.5
    # Columns are focal planes, rows are sites touched on the way in or out.
    travel = np.where(z[None, :] <= n / 2, z[:, None], n - z[:, None])
    trans = np.exp(-mu * travel)
    offset = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    x = heads.profile(b)
    return dict(
        properties=b,
        z=z,
        focus=np.diag(trans),
        signal=np.maximum(x, x[::-1]),
        linear=kernel(n, 1)[offset] * trans,
        quadratic=kernel(n, 2)[offset] * trans**2,
    )


def schedule(focus, lanes, linear, constant_speed=False):
    """Equal focal dose with fixed mean or instantaneous speed.

    H is the unknown local power giving half-fade at reference dwell.
    The linear share at H is f. A power x*H gives normalized dose rate
    f*x+(1-f)*x^2. Optimize peak power by giving dim planes more time.
    """

    def times(power_ratio):
        x = focus * power_ratio
        return 1 / (linear * x + (1 - linear) * x**2)

    if constant_speed:
        # Rationalized positive root of f*x+(1-f)*x^2 = 1/lanes.
        x = (2 / lanes) / (linear + np.sqrt(linear**2 + 4 * (1 - linear) / lanes))
        return x / focus, np.full_like(focus, lanes)
    peak = brentq(lambda a: times(a).mean() - lanes, 1e-6, 100)
    return np.full_like(focus, peak), times(peak)


def apply(kernel_matrix, v):
    return np.einsum("ij,j->i", kernel_matrix, v)


def read_plan(s, lanes, mode, power):
    x = s["signal"]
    flat = np.ones_like(x)
    if mode == "adaptive":
        # More time for dimmer depths.
        return lanes * (1 / x) / np.mean(1 / x), power * flat
    if mode == "power":
        # Same mean power and read time as adaptive, with constant speed.
        return lanes * flat, power * (1 / x) / np.mean(1 / x)
    if mode != "fixed":
        raise ValueError(mode)
    return lanes * flat, power * flat


def cycle(
    s,
    lanes=2,
    linear=0.0,
    mode="adaptive",
    yield_fraction=1.0,
    power=1.2,
    scans=SCANS,
    cap=CAP,
    constant_speed=False,
):
    b = s["properties"]
    z = s["z"]
    f = linear
    write_power, write_time = schedule(s["focus"], lanes, f, constant_speed)
    peak = write_power.max()
    # Condition on an unwritten site. Remove only its own nominal write.
    # Average log dose across random half-filled surrounding sites.
    spill = (
        f * apply(s["linear"], write_time * write_power)
        + (1 - f) * apply(s["quadratic"], write_time * write_power**2)
        - 1
    )
    blank = np.exp(-lab.D * 0.5 * spill)
    read_time, read_power = read_plan(s, lanes, mode, power)
    signal = 2 * s["signal"] * yield_fraction * read_time * read_power / b["read_mW"]
    # Log fading accumulated over complete reads is a/H + b2/H^2.
    a = scans * lab.D * f * apply(s["linear"], read_time * read_power)
    b2 = scans * lab.D * (1 - f) * apply(s["quadratic"], read_time * read_power**2)
    limit = -np.log1p(-LOSS)
    h_each = (a + np.sqrt(a**2 + 4 * limit * b2)) / (2 * limit)
    h_min = h_each.max()
    h_max = cap / peak

    def survival(h):
        return np.exp(-a / h - b2 / h**2)

    wear = survival(h_min)
    wear_cap = survival(h_max)
    center = len(z) // 2
    # Counts scale is for a bright reference, separate from write spill.
    # Multiplying by wear assumes locally uniform fading over the read PSF.
    return dict(
        lanes=lanes,
        mode=mode,
        constant_write_speed=constant_speed,
        yield_fraction=yield_fraction,
        linear_fraction_at_H=f,
        full_reads=scans,
        mean_read_mW_per_lane=read_power.mean(),
        peak_read_mW_per_lane=read_power.max(),
        mean_read_MB_s=10 * lanes / read_time.mean(),
        mean_write_MB_s=10 * lanes / write_time.mean(),
        slowest_read_MB_s=10 * lanes / read_time.max(),
        slowest_write_MB_s=10 * lanes / write_time.max(),
        minimum_postwrite_blank_survival=blank.min(),
        centre_postwrite_blank_survival=blank[center],
        worst_blank_depth_um=z[blank.argmin()],
        weakest_bright_counts_fresh=signal.min(),
        weakest_bright_counts_after_reads_at_Hmin=(signal * wear).min(),
        wear_limiting_depth_um=z[h_each.argmax()],
        H_min_mW_for_read_life=h_min,
        H_max_mW_at_write_cap=h_max,
        min_peak_write_mW_per_lane=h_min * peak,
        min_peak_write_mW_all_lanes=h_min * peak * lanes,
        min_read_survival_at_write_cap=wear_cap.min(),
        weakest_bright_counts_after_reads_at_write_cap=(signal * wear_cap).min(),
        wear_and_bright_screen_possible_at_cap=bool(
            h_min <= h_max and (signal * wear_cap).min() >= FLOOR
        ),
    )


def study():
    s = slab()
    b = s["properties"]
    depth = s["focus"].min()
    rows = [
        cycle(s, lanes=n, mode=mode, yield_fraction=y)
        for n, mode, y in (
            (2, "adaptive", 1),
            (2, "power", 1),
            (3, "adaptive", 1),
            (3, "power", 1),
            (4, "fixed", 1),
            (3, "power", 0.25),
            (8, "power", 0.25),
            (9, "power", 0.25),
            (3, "power", 0.75),
        )
    ]
    rows.append(cycle(s, lanes=3, mode="power", yield_fraction=0.25, power=3.6))
    strict = [
        cycle(s, lanes=n, mode="power", yield_fraction=y, power=p, constant_speed=True)
        for n, y, p in (
            (2, 1, 1.2),
            (2, 1, 1.35),
            (3, 1, 1.2),
            (3, 0.25, 1.2),
            (5, 0.25, 2.16),
            (6, 0.25, 1.76),
            (9, 0.25, 1.2),
        )
    ]
    mixes = [
        cycle(s, lanes=3, mode="power", constant_speed=True, linear=f)
        for f in (0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1)
    ]
    critical = brentq(
        lambda f: cycle(s, lanes=3, mode="power", constant_speed=True, linear=f)[
            "min_peak_write_mW_per_lane"
        ]
        - CAP,
        0,
        1,
    )
    return dict(
        description="Idealized centre-site exposure and photon screening only, no material measurements or file tests",
        geometry=lab.geometry(gap=1, depth_um=len(s["z"])),
        read_405nm=True,
        collectors_per_lane=2,
        retention_requirement=1 - LOSS,
        bright_reference=FLOOR,
        illustrative_optical_cap_mW_per_lane=CAP,
        mu_per_um=b["best_mu_per_um"],
        centre_transmission=depth,
        centre_uncompensated_fade_at_H_quadratic=1 - np.exp(-lab.D * depth**2),
        centre_compensation_at_fixed_time=1 / depth,
        quadratic=rows,
        fixed_speed_quadratic=strict,
        three_lane_mixture=mixes,
        three_lane_linear_share_at_wear_limit=critical,
    )


if __name__ == "__main__":
    lab.OUT.mkdir(exist_ok=True)
    data = study()
    (lab.OUT / "cycle.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    for r in data["fixed_speed_quadratic"] + data["three_lane_mixture"]:
        print(
            r["lanes"],
            r["mode"],
            r["yield_fraction"],
            r["linear_fraction_at_H"],
            *(
                round(r[k], 4)
                for k in (
                    "minimum_postwrite_blank_survival",
                    "weakest_bright_counts_fresh",
                    "weakest_bright_counts_after_reads_at_Hmin",
                    "H_min_mW_for_read_life",
                    "H_max_mW_at_write_cap",
                    "min_peak_write_mW_per_lane",
                    "min_read_survival_at_write_cap",
                    "weakest_bright_counts_after_reads_at_write_cap",
                )
            ),
        )
    print("Linear share at wear limit", data["three_lane_linear_share_at_wear_limit"])

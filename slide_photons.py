"""Conditional one-sided fluorescence budget on a uniform, transparent slide."""

import math
import json
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
import numpy as np
from slide_lab import D, NA, INDEX, ZR, SIGMA, LAMBDA, OUT, PITCH, geometry


def photo_fraction(mu, depth=455.5, thickness=911.0):
    # Matched excitation and collection. Radial integral gives 1/(2 R).
    # tan substitution cancels the confocal Lorentzian's Jacobian.
    f = (1 - math.sqrt(1 - (NA / INDEX) ** 2)) / 2

    def integrand(t):
        return math.exp(-mu * (depth + ZR * math.tan(t)))

    a = -math.atan(depth / ZR)
    b = math.atan((thickness - depth) / ZR)
    return (
        0.5
        * f
        * mu
        * ZR
        * quad(integrand, a, b, epsabs=1e-10, points=[0], limit=150)[0]
    )


def read_sum(planes=911, spacing=1.0, order=2):
    # Sum exposure on the central site of an aligned lattice of full reads.
    # Direct sum for narrow spots and Poisson summation for broad ones.
    j = np.arange(planes) - planes // 2
    R = 1 + (j * spacing / ZR) ** 2
    a = order * PITCH**2 / (2 * SIGMA**2 * R)
    x = np.arange(1.0, 9.0)
    narrow = a > np.pi

    def tail(a):
        return (1 + 2 * np.sum(np.exp(-a[:, None] * x**2), axis=1)) ** 2

    xy = np.where(narrow, tail(a), np.pi / a * tail(np.pi**2 / a))
    return np.sum(xy * R ** (-order))


def budget():
    dt = geometry()["site_ns_at_10MBs"] * 1.0e-9
    photons = 0.0012 * dt * LAMBDA * 1e-6 / (6.62607015e-34 * 299792458)
    best = minimize_scalar(
        lambda a: -photo_fraction(math.exp(a)), bounds=(-18, 0), method="bounded"
    )
    bright = -photons * best.fun
    scale = math.sqrt(-math.log(0.9) / (D * 100 * read_sum()))
    return dict(
        read_mW=1.2,
        read_ns=dt * 1e9,
        thickness_um=911,
        center_um=455.5,
        incident_photons=photons,
        fraction=-best.fun,
        best_mu_per_um=math.exp(best.x),
        ideal_bright_counts=bright,
        power_factor_for_12000=12000 / bright,
        MB_s_for_12000=10 * bright / 12000,
        read_factor_per_scan_p2=read_sum(),
        max_read_write_ratio_at_same_dwell_100_scans_10pct_loss_p2=scale,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    result = budget()
    print(result)
    (OUT / "photons.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

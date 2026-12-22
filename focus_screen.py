"""Screen effective optical response laws, not named substances.
Only the central site, nearest-face illumination and a spatially uniform,
unsaturated Gaussian model. No operations on actual samples.
"""

import math
import csv
import json
from pathlib import Path
import numpy as np
from slide_lab import NA, SIGMA, LAMBDA, PITCH, geometry

OUT = Path(__file__).parent / "focus_results"
N = 911
Z = N / 2
DWELL = geometry()["site_ns_at_10MBs"] * 1e-9
CAP_W = 0.10
BUDGET = 8000
SCANS = 100
LOG = math.log(2.0)


def length(index=1.5):
    return math.pi * index * (2 * SIGMA) ** 2 / LAMBDA


def visit(gap=1.0, power=0.02, count=100, order=1.0, index=1.5):
    # Ratio of the light passing the first spot to the peak of the read beam.
    # Neglect attenuation over the short gap. One full-intensity write halves
    # target brightness. Same dwell for reads and writes.
    fraction = 1 / (1 + (gap / length(index)) ** 2)
    loss = -math.expm1(-LOG * count * (power * fraction) ** order)
    return dict(fraction=fraction, additional_loss=loss)


def lattice(p, index, tau):
    # Sum a full aligned lattice of Gaussian exposures over all N layers.
    # tau is the natural-log optical depth from one face to the centre.
    # Read and write each use equal in-focus power at every layer, so
    # at the centre shallower foci have a residual exp(-mu*distance).
    s = np.arange(N) - N // 2
    r = 1 + (s / length(index)) ** 2
    a = p * PITCH**2 / (2 * SIGMA**2 * r)
    b = np.maximum(a, math.pi**2 / a)
    lattice_sum = (
        1 + 2 * np.exp(-b[:, None] * np.arange(1, 10) ** 2).sum(axis=1)
    ) ** 2 * np.maximum(1, math.pi / a)
    return float(np.sum(lattice_sum * np.exp(-tau * np.abs(s) * p / Z) / r**p))


def signal(index, tau):
    # Ideal photons detected at centre per watt incident at face, per lane
    # dwell unit. Matched Gaussian readout, two collection cones. Integrate
    # over depth using theta. The centre's integral is even after symmetrising.
    from scipy.integrate import quad

    zr = length(index)
    cone = (1 - math.sqrt(1 - (NA / index) ** 2)) / 2
    mu = tau / Z
    integral = (
        2
        * quad(
            lambda t: math.cosh(mu * zr * math.tan(t)),
            0,
            math.atan(Z / zr),
            epsabs=1e-10,
        )[0]
    )
    fraction = cone * mu * zr * math.exp(-tau) * integral
    return DWELL * LAMBDA * 1e-6 / (6.62607015e-34 * 299792458) * fraction


def optimized_gap(K):
    # Half of the *other* sites are written on average. Over all log-doses d,
    # maximize exp(-k*d)*(1-exp(-d)). Report local contrast on a 0..1 scale.
    k = 0.5 * (K - 1.0)
    d = math.log1p(1 / k)
    return d, math.exp(-k * d) * (-math.expm1(-d))


def screen():
    # An optimistic hypothetical material which *just* reaches 50% write
    # at the centre with this power ceiling. Unknown chemical sensitivity
    # may be worse. Fix linear share at that focal write intensity.
    indices = [1.4, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7]
    depths = [
        0.025,
        0.05,
        0.1,
        0.2,
        0.35,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        2.0,
        2.5,
        3.0,
        4.0,
    ]
    laws = [(float(p), 0.0) for p in (1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0)]
    laws += [(2.0, f) for f in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1)]
    for idx in indices:
        for tau in depths:
            coeff = signal(idx, tau)
            kernels = {p: lattice(p, idx, tau) for p, _ in laws}
            for p, f in laws:
                k1, kp = kernels[1.0], kernels[p]
                K = f * k1 + (1 - f) * kp
                # Background left on a nominally blank site after the write.
                blank = math.exp(-LOG * 0.5 * (K - 1))
                for beams in [1, 2, 3, 6]:
                    for eta in [0.1, 0.25, 0.5, 1.0]:
                        # Demand 8000 emitted/detected reference counts even
                        # with 10% loss from read wear (no spill in reference).
                        needed = BUDGET / (0.9 * coeff * eta * beams)
                        q = needed / CAP_W
                        survival = math.exp(
                            -LOG * SCANS * (f * k1 * q + (1 - f) * kp * q**p)
                        )
                        yield dict(
                            index=idx,
                            tau=tau,
                            exponent=p,
                            linear_share=f,
                            beams=beams,
                            yield_fraction=eta,
                            centre_blank=blank,
                            required_read_mW=needed * 1000,
                            centre_read_retention=survival,
                            passes=int(survival >= 0.9 and blank >= 0.9 and q <= 1),
                        )


def thermal(beams=6, heat_capacity=2.247e6):
    # Upper envelope for one isolated pulse from the nearest face at midplane,
    # homogeneous linear absorption at any constant mu, no diffusion, all heat.
    return (
        beams
        * DWELL
        * CAP_W
        / (math.e * Z * 1e-6 * 2 * math.pi * (SIGMA * 1e-6) ** 2 * heat_capacity)
    )


def main():
    OUT.mkdir(exist_ok=True)
    data = list(screen())
    with (OUT / "grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    groups = []
    for p, f in sorted({(r["exponent"], r["linear_share"]) for r in data}):
        group = [r for r in data if (r["exponent"], r["linear_share"]) == (p, f)]
        passed = [r for r in group if r["passes"]]
        groups.append(
            dict(
                exponent=p,
                linear_share=f,
                assumptions=len(group),
                passes=len(passed),
                max_blank=max(r["centre_blank"] for r in group),
                min_beams_quarter_yield=min(
                    (r["beams"] for r in passed if r["yield_fraction"] == 0.25),
                    default=None,
                ),
            )
        )
    result = dict(
        total=len(data),
        groups=groups,
        temperature_K=[thermal(b) for b in (1, 6)],
        isolated_100_visits={str(p): visit(order=p) for p in (1, 2)},
        max_linear_contrast=max(
            optimized_gap(lattice(1.0, idx, tau))[1]
            for idx in {row["index"] for row in data}
            for tau in {row["tau"] for row in data}
        ),
        nominal_reference={
            str(p): dict(
                exposure=lattice(p, 1.5, 1.0),
                optimum_pure_dose_gap=optimized_gap(lattice(p, 1.5, 1.0)),
            )
            for p in [1, 1.5, 2, 3]
        },
    )
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()

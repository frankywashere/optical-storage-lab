"""Uniform fluorescent slab, access from one or both faces, and parallel reads.

These are photon-budget scenarios, not measurements of any particular slide.
"""

import json
import math
import numpy as np
import packet
import slide_lab as lab
import slide_photons as photons

TARGETS = (8000, 12000)


def profile(b):
    """Hold the original, centre-optimised absorption fixed for every layer."""
    thickness = b["thickness_um"]
    return np.array(
        [
            b["incident_photons"]
            * photons.photo_fraction(b["best_mu_per_um"], z, thickness)
            for z in np.arange(0.5, thickness)
        ]
    )


def scenario(
    x,
    label,
    lanes=1,
    collectors=1,
    nearest=True,
    adaptive=False,
    shared=False,
    efficiency=1.0,
):
    """Scale dwell by lane count at fixed aggregate 10 MB/s.

    Independent lateral tiles are assumed. Each site has one incident beam.
    Two separate collection cones can monitor that same beam's fluorescence.
    """
    signal = np.maximum(x, x[::-1]) if nearest else x
    beam = 1 / lanes if shared else 1
    scale = np.ones_like(signal)
    if adaptive:
        scale = 1 / signal
        scale /= np.mean(scale)
    dwell = lanes * scale
    each = signal * beam * efficiency * dwell
    total = collectors * each
    centre = len(x) // 2
    assert np.isclose(dwell.mean(), lanes)
    return dict(
        name=label,
        illumination_from_nearest_face=nearest,
        lanes=lanes,
        collectors_per_lane=collectors,
        source_power_mW=1.2 * beam * lanes,
        collection_relative_to_ideal=efficiency,
        depth_adaptive=adaptive,
        mean_aggregate_MB_s=10,
        centre_aggregate_MB_s=float(10 / scale[centre]),
        peak_aggregate_MB_s=float(10 / scale.min()),
        centre_dwell_ns=float(lab.geometry()["site_ns_at_10MBs"] * dwell[centre]),
        centre_signal_per_collector=float(each[centre]),
        centre_bright_counts=float(total[centre]),
        centre_background=float(lab.BG * collectors * dwell[centre]),
        worst_plane_bright_counts=float(total.min()),
        passes_signal_floor={str(t): bool(total.min() >= t) for t in TARGETS},
        ideal_average_MB_s_at_floor={
            str(t): float(10 * total.min() / t) for t in TARGETS
        },
    )


def file_checks(rows):
    """Reuse the earlier central patch and apply a separate photon/noise model."""
    for r in rows:
        r["central_files"] = []
    for seed in lab.SEEDS:
        bits, data = lab.pages_for(911, seed)
        image = lab.read_image(bits, gap=1, order=2)
        for r in rows:
            n = r["centre_bright_counts"]
            bg = r["centre_background"]
            # Independent Poisson detectors sum to a Poisson with summed means.
            # Use one noise stream per file across the compared arrangements.
            y = np.random.default_rng([seed, 20309]).poisson(n * image + bg)
            answer = lab.classify(y)
            try:
                ok = packet.decode(answer.ravel()) == data
            except ValueError:
                ok = False
            # Independent draw sensitivity. No bleaching or accumulated reads.
            rng = np.random.default_rng([seed, 378])
            exact_draws = 0
            for obs in rng.poisson(n * image + bg, size=(100, *lab.SHAPE)):
                try:
                    exact_draws += int(packet.decode(lab.classify(obs).ravel()) == data)
                except ValueError:
                    pass
            r["central_files"].append(
                dict(
                    seed=seed,
                    exact=bool(ok),
                    independent_noise_successes_of_100=exact_draws,
                    errors=int(np.count_nonzero(answer != bits[455])),
                )
            )
    for r in rows:
        r["exact"] = sum(k["exact"] for k in r["central_files"])
        r["noise_successes_of_300"] = sum(
            k["independent_noise_successes_of_100"] for k in r["central_files"]
        )


def study():
    b = photons.budget()
    x = profile(b)
    rows = [
        scenario(x, "one_face", nearest=False),
        scenario(x, "near_face"),
        scenario(x, "second_collector", collectors=2),
        scenario(x, "two_lanes_shared_power", 2, 2, shared=True),
        scenario(x, "two_lanes", 2, 2),
        scenario(x, "two_lanes_adaptive", 2, 2, adaptive=True),
        scenario(x, "three_lanes_adaptive", 3, 2, adaptive=True),
        scenario(
            x, "two_lanes_adaptive_quarter_yield", 2, 2, adaptive=True, efficiency=0.25
        ),
        scenario(x, "four_lanes", 4, 2),
    ]
    file_checks(rows)
    lanes = []
    for adaptive in (False, True):
        for nc in (1, 2):
            basic = scenario(x, "base", 1, nc, adaptive=adaptive)[
                "worst_plane_bright_counts"
            ]
            for eff in (1.0, 0.25):
                lanes.append(
                    dict(
                        depth_adaptive=adaptive,
                        collectors_per_lane=nc,
                        yield_relative_to_ideal=eff,
                        lanes_at_1p2_mW_each={
                            str(t): math.ceil(t / (basic * eff)) for t in TARGETS
                        },
                    )
                )
    return dict(
        assumptions="Separate lateral tiles, no overhead, equal area per depth, one source per lane, no emitted-light loss. Background 50 counts per collector per 9.375 ns. Only central 211-byte files decoded.",
        baseline=b,
        planes=len(x),
        near_face_harmonic_mean_counts=float(1 / np.mean(1 / np.maximum(x, x[::-1]))),
        cases=rows,
        lanes=lanes,
    )


if __name__ == "__main__":
    r = study()
    lab.OUT.mkdir(exist_ok=True)
    (lab.OUT / "heads.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    for row in r["cases"]:
        print(
            row["name"],
            round(row["worst_plane_bright_counts"]),
            row["exact"],
            round(row["centre_aggregate_MB_s"], 3),
            round(row["peak_aggregate_MB_s"], 3),
            [v["errors"] for v in row["central_files"]],
        )

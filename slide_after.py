"""Test independent payloads on the centre patch using all-depth wear budgets.

This combines a spatial image for a quadratic material with the weakest
bright reference across all planes. The additional mixture and contrast
cases are stress proxies, not a simulation of the full photochemistry.
"""

import json
import numpy as np
import packet
import slide_cycle as cycle
import slide_lab as lab

SEEDS = tuple(range(671201, 671213))
DRAWS = 20
N = 911


def cases():
    data = cycle.study()
    base = data["three_lane_mixture"][0]["centre_postwrite_blank_survival"]

    def make(row, timing="after", contrast=1.0):
        f = row["linear_fraction_at_H"]
        key = (
            "weakest_bright_counts_fresh"
            if timing == "fresh"
            else "weakest_bright_counts_after_reads_at_write_cap"
        )
        factor = row["centre_postwrite_blank_survival"] / base if f else 1.0
        return dict(
            lanes=row["lanes"],
            yield_fraction=row["yield_fraction"],
            mean_read_mW=round(float(row["mean_read_mW_per_lane"]), 5),
            timing=timing,
            linear_fraction_proxy=f,
            relative_blank_factor=factor,
            bright_counts=row[key],
            background=2 * lab.BG * row["lanes"],
            contrast_fraction=contrast,
            retains_90_percent=bool(row["min_read_survival_at_write_cap"] >= 0.90),
            trials=[],
        )

    rows = data["fixed_speed_quadratic"]
    result = [make(r, timing) for r in rows for timing in ("fresh", "after")]
    result.extend(
        make(r)
        for r in data["three_lane_mixture"]
        if r["linear_fraction_at_H"] in (0.0001, 0.001)
    )
    result.extend(
        make(r, contrast=c)
        for r in rows
        if r["lanes"] in (3, 6) and (r["yield_fraction"] == 1 or r["lanes"] == 6)
        for c in (0.9, 0.8)
    )
    return result


def expected(image, r):
    mean = image.mean()
    attenuated = mean + r["contrast_fraction"] * (image - mean)
    return (
        r["background"] + r["bright_counts"] * r["relative_blank_factor"] * attenuated
    )


def evaluate(bits, original, image, r, seed, index, draws=DRAWS):
    rng = np.random.default_rng([seed, 72009, index])
    mean = expected(image, r)
    exact = []
    errors = []
    for obs in rng.poisson(mean, size=(draws, *mean.shape)):
        answer = lab.classify(obs)
        errors.append(int(np.count_nonzero(answer != bits)))
        try:
            ok = packet.decode(answer.ravel()) == original
        except ValueError:
            ok = False
        exact.append(bool(ok))
    return dict(
        seed=seed,
        first_exact=exact[0],
        first_raw_errors=errors[0],
        exact_including_first=sum(exact),
        total_raw_errors=sum(errors),
    )


def study(seeds=SEEDS, draws=DRAWS):
    rows = cases()
    for seed in seeds:
        bits, original = lab.pages_for(N, seed)
        image = lab.read_image(bits, gap=1, order=2)
        for i, r in enumerate(rows):
            r["trials"].append(
                evaluate(bits[N // 2], original, image, r, seed, i, draws)
            )
    for r in rows:
        r["first_exact_files"] = sum(t["first_exact"] for t in r["trials"])
        r["exact_noise_draws"] = sum(t["exact_including_first"] for t in r["trials"])
        r["raw_ber"] = sum(t["total_raw_errors"] for t in r["trials"]) / (
            len(seeds) * draws * np.prod(lab.SHAPE)
        )
    return dict(
        assumptions="Quadratic central images, weakest plane signal scale, ideal registration. Mixed and reduced-contrast rows are proxies.",
        planes=N,
        central_file_bytes=lab.SIZE,
        seeds=list(seeds),
        draws_per_seed_including_first=draws,
        full_scans_before_after_snapshot=cycle.SCANS,
        rows=rows,
    )


if __name__ == "__main__":
    lab.OUT.mkdir(exist_ok=True)
    out = study()
    (lab.OUT / "after.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for r in out["rows"]:
        print(
            r["lanes"],
            r["yield_fraction"],
            r["mean_read_mW"],
            r["timing"],
            r["linear_fraction_proxy"],
            r["contrast_fraction"],
            round(r["bright_counts"]),
            round(r["relative_blank_factor"], 4),
            r["first_exact_files"],
            r["exact_noise_draws"],
            round(100 * r["raw_ber"], 4),
        )

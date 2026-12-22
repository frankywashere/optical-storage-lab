"""Produce threshold contours along the original groove for the explainer."""

from formation import unit, dose, required, span, np, save
import json


def generate():
    rows = []
    x = np.arange(-195, 195.001, 0.5)
    for d in [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.8410273081924577]:
        h, w = unit(x, 0, d)
        power = required(d)
        for offset in range(-5, 6):
            p = power * (1 + offset * 0.01)
            c = -np.expm1(-dose(h, w, p))
            rows.append(
                dict(
                    ns=round(d, 3),
                    percent=offset,
                    relative_power=round(p, 4),
                    core=round(span(x, c, 0.5), 1),
                    outer=round(span(x, c, 0.1), 1),
                    peak=round(c.max(), 4),
                )
            )
    save("profiles.csv", rows)
    print(
        json.dumps(
            [[r["core"], r["outer"], round(r["relative_power"], 2)] for r in rows],
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    generate()

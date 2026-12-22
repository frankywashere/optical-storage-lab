"""Recompute the read-time comparison, sample overlap and layout from recorded packet gaps."""

from math import pi, floor
from pathlib import Path
import csv, sys

HERE = Path(__file__).resolve().parent
LAYERS = (140, 141, 152, 255)
WIDTHS = (684, 684, 676, 676)
SPEEDS = (4, 8, 16, 32)


def load(p):
    with p.open() as fp:
        return list(csv.DictReader(fp))


def validate():
    older = {
        int(r["layer"]): r
        for r in load(HERE.parent / "aperture_next" / "results" / "strongest.csv")
    }
    assert len(older) == 4
    cases = {}
    signatures = {}
    for r in load(HERE / "measurements.csv"):
        fac = int(r["slow"])
        layer = int(r["layer"])
        assert layer in range(4) and fac in SPEEDS
        assert (fac, layer) not in cases
        assert int(r["width"]) == WIDTHS[layer] and int(r["mid"]) == LAYERS[layer]
        assert int(r["seed"]) == 8820000 + LAYERS[layer]
        for k, z in dict(
            pitch=148, rows=24, passes=64, packets=36, drift=0, wrong=0, slips=0
        ).items():
            assert int(r[k]) == z
        assert float(r["read_m_s"]) == 3.845 / fac and float(r["scale"]) == 1.25
        gaps = list(map(int, r["gaps"].split()))
        assert sorted(set(gaps)) == gaps and set(gaps) <= set(range(36))
        found = set(range(36)) - set(gaps)
        assert len(found) == int(r["correct"]) >= int(r["basic"]) >= 0
        assert len(found) * WIDTHS[layer] == int(r["exact_user_bytes"])
        sig = (r["source"], r["written"])
        assert all(len(bytes.fromhex(x)) == 32 for x in sig)
        assert sig == signatures.setdefault(layer, sig)
        if fac == 4:
            for k in (
                "layer",
                "width",
                "pitch",
                "scale",
                "slow",
                "drift",
                "rows",
                "seed",
                "packets",
                "basic",
                "correct",
                "wrong",
                "slips",
            ):
                assert float(r[k]) == float(older[layer][k]), (k, r[k], older[layer][k])
        cases[fac, layer] = found
    assert len(cases) == 16 and len(set(signatures.values())) == 4
    return cases


def table():
    cases = validate()
    band = 160 * 12
    strip = 1596 * 148
    usable = sum(
        floor(2 * pi * (24000000 + i * band) / strip) for i in range(34000000 // band)
    )
    sets = usable // 367
    assert sets == 52596 and sets * 18 * 177 * sum(WIDTHS) == 455792728320
    union = set()
    size = lambda hits: sum(WIDTHS[layer] for layer, i in hits)
    for s in SPEEDS:
        recovered = {(layer, i) for layer in range(4) for i in cases[s, layer]}
        if s == 4:
            baseline = recovered
        before = len(union)
        union.update(recovered)
        # One serial spot, keeping all 64 passes, excluding calibration and seeks.
        seconds = strip * 1e-9 * 12 * 64 * s / 3.845
        days = seconds * 360 * 4 * sets / 86400
        yield dict(
            time_factor=s,
            read_m_s=3.845 / s,
            relative_photons_vs_4=s // 4,
            seconds_per_strip=round(seconds, 6),
            days_per_layout=round(days, 2),
            layer0=len(cases[s, 0]),
            layer1=len(cases[s, 1]),
            layer2=len(cases[s, 2]),
            layer3=len(cases[s, 3]),
            exact=len(recovered),
            user_bytes=size(recovered),
            gain_over_4=len(recovered) - len(baseline),
            new_vs_4=len(recovered - baseline),
            lost_vs_4=len(baseline - recovered),
            new_cumulative=len(union) - before,
            union=len(union),
            union_bytes=size(union),
        )
    assert len(baseline) == 27


if __name__ == "__main__":
    results = list(table())
    summary = HERE / "summary.csv"
    if sys.argv[1:] == ["build"]:
        with summary.open("w") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    assert load(summary) == [{k: str(v) for k, v in row.items()} for row in results]
    print(
        "16 layer trials checked. Matched the previous 4x controls, mask and source identities, packet counts, overlap, time and geometry."
    )

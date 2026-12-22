import numpy as np, csv, math
from formation import OUT, unit, profile, required, save, pcrit
from demo import recover
from levels import encoded, decode
from reader import DS
from coatings import MODELS


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def crosscheck():
    models = {str(m["id"]): m for m in MODELS}
    assert len(models) == 257
    counts = []
    for source in (
        "uniform_tune",
        "uniform_check",
        "uniform_full",
        "broad_confirm",
        "broad_repeat",
    ):
        rows = read(source)
        conditions = set((r["test"], int(r["looks"]), int(r["pitch_nm"])) for r in rows)
        for noise, looks, pitch in sorted(conditions):
            group = [
                r
                for r in rows
                if (r["test"], int(r["looks"]), int(r["pitch_nm"]))
                == (noise, looks, pitch)
            ]

            def total(field):
                return sum(int(r[field]) for r in group)

            n = {
                "uniform_tune": 28,
                "uniform_check": 20,
                "uniform_full": 257,
                "broad_confirm": 257,
                "broad_repeat": 10,
            }[source]
            assert (
                len(group)
                == len({r["model"] for r in group})
                == len({r["seed"] for r in group})
                == n
            )
            if n == 257:
                assert {r["model"] for r in group} == set(models)
            assert not total("wrong")
            for r in group:
                m = models[r["model"]]
                assert m["layer"] == int(r["layer"])
                if source.startswith("broad"):
                    assert (m["reaction"] >= 8.0) == (float(r["p1"]) == 0.69)
            nslots = math.floor(math.pi * (58**2 - 24**2) * 1e12 / (320 * pitch))
            gb = nslots // (125 * 2040) * 120 * int(group[0]["payload"]) * 4 / 1e9
            assert all(abs(float(r["gb"]) - gb) < 1e-8 for r in group)
            counts.append(
                dict(
                    table=source,
                    noise=noise,
                    reads=looks,
                    pitch_nm=pitch,
                    decimal_gb=gb,
                    models=n,
                    all_correct=sum(r["files"] == r["exact"] for r in group),
                    exact=total("exact"),
                    files=total("files"),
                    bytes_tested=total("files") * int(group[0]["payload"]),
                    raw_ber=total("bit_errors") / (4080 * total("files")),
                    worst_raw_ber=max(float(r["ber"]) for r in group),
                    silent_errors=total("wrong"),
                    table_clips=total("clips"),
                )
            )
    assert not set(x["model"] for x in read("uniform_tune")) & set(
        x["model"] for x in read("uniform_check")
    )
    save("crosscheck.csv", counts)
    for r in counts:
        print(
            r["table"],
            r["noise"],
            r["reads"],
            r["pitch_nm"],
            r["exact"],
            r["files"],
            r["table_clips"],
        )


def audit():
    assert len(read("grid")) == 22 * 211
    x = np.arange(-200.0, 200.1, 0.25)
    # Independent spatial/time refinements, fixed settings.
    errors = []
    for d in (0.25, 0.5, 1.0, 2.0, DS[-1]):
        ref = next(
            r
            for r in read("formation")
            if r["case"] == "nominal" and float(r["duration_ns"]) == d
        )
        h, w = unit(x, 0.0, d, dt=0.005, order=12)
        c = profile(x, h, w, float(ref["power_ratio"]))
        errors.append(abs(c["length_nm"] - float(ref["length_nm"])))
        assert abs(pcrit(d, 0.005) / pcrit(d) - 1) < 0.00015
        assert abs(required(d, dt=0.005) / float(ref["power_ratio"]) - 1) < 0.00015
    assert max(errors) < 0.1
    print("Largest change in length under time and space refinement", max(errors), "nm")
    for b, n in [(2, 425), (3, 660), (3, 505), (2, 395)]:
        data = np.random.default_rng(7).bytes(n)
        _, code = encoded(data, b)
        assert decode(10.0 * (1.0 - 2.0 * code), b, n) == data
        assert decode(np.zeros(2040 * b), b, n) is None
    for j in range(4):
        data = recover(j, OUT / f"trace{j}.npz")
        assert data == (OUT / f"source{j}.bin").read_bytes()
        for pitch in (145, 150):
            name = OUT / f"tuned{pitch}_{j}"
            with np.load(name.with_suffix(".npz")) as samples:
                assert set(samples) == {"pitch_nm", "training", "public", "signal"}
            assert (
                recover(j, name.with_suffix(".npz"))
                == name.with_suffix(".bin").read_bytes()
            )
    print("All 12 trace replays match. Blank decoder input rejected.")
    output = []
    for name in ["validation", "finecheck", "stresscheck"]:
        allrows = read(name)
        for base, test in sorted(set((r["base"], r["test"]) for r in allrows)):
            rows = [r for r in allrows if (r["base"], r["test"]) == (base, test)]

            def total(k):
                return sum(int(i[k]) for i in rows)

            assert not total("wrong") and not total("clips")
            assert len(set(r["seed"] for r in rows)) == len(rows)
            assert {int(r["layer"]) for r in rows} == set(range(4))
            actual = 0
            for r in rows:
                nslots = math.floor(
                    math.pi * (58**2 - 24**2) * 1e12 / (320 * float(r["pitch_nm"]))
                )
                gb = nslots // (125 * 2040) * 120 * int(r["payload"]) / 1e9
                assert abs(4 * gb - float(r["gb"])) < 1e-7
                actual += gb
            gb = actual * 4 / len(rows)
            nbits = sum(int(r["files"]) * int(r["bits"]) * 2040 for r in rows)
            recovered = total("exact")
            if name in ["validation", "finecheck"]:
                assert recovered == total("files")
            output.append(
                dict(
                    test_group=name,
                    format=base,
                    noise=test,
                    decimal_gb=gb,
                    files=total("files"),
                    bytes_tested=sum(int(r["files"]) * int(r["payload"]) for r in rows),
                    exact=recovered,
                    bit_errors=total("bit_errors"),
                    coded_bits=nbits,
                    ber=total("bit_errors") / nbits,
                )
            )
    save("overview.csv", output)
    for line in output:
        print(line)
    # Sensitivity of the former 2.841 ns result at unchanged model power.
    import pulse_channel as pc

    d = DS[-1]
    pc.PULSES["legacy_recheck"] = ((0.0, d, 1.0),)
    xs = np.arange(-135.0, 135.01, 0.25)
    rows = []
    for n in (24, 48, 96, 192, 384):
        phys = pc.Physics(dt=d / n)
        h = pc.heat(xs, 0.0, phys, [("legacy_recheck", 1.0, 0.0)])
        rows.append(
            dict(
                samples_per_pulse=n,
                **profile(xs, h * (1.85 * 12 / 9), np.full(len(h), phys.dt / 0.5), 1.0),
            )
        )
    h, w = unit(xs, 0.0, d, dt=0.005)
    rows.append(dict(samples_per_pulse="continuous source", **profile(xs, h, w, 1.0)))
    save("old_vs_refined.csv", rows)
    print("Original time-step sequence", [round(r["length_nm"], 3) for r in rows])
    crosscheck()


if __name__ == "__main__":
    audit()

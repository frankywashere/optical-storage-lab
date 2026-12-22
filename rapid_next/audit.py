"""Derive time budgets, packet counts and file recovery directly from the saved records."""

from pathlib import Path
import csv, sys, math
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import slow_outer

OUT = HERE / "results"
WIDTHS = (688, 676, 688, 688)
AREA = sum(
    math.floor(math.tau * r / (143 * 1596))
    for r in range(24000000, 58000001 - 1920, 1920)
)
SETS = AREA // 367
CAP = SETS * 18 * 177 * sum(WIDTHS)
SECONDS = 1596 * 143.0e-9 * 12 / 3.845
assert SETS == 54436 and round(CAP / 1e9, 2) == 475.21


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    p = OUT / (name + ".csv")
    if sys.argv[1:] == ["build"]:
        with p.open("w") as fp:
            t = csv.DictWriter(fp, fieldnames=list(rows[0]))
            t.writeheader()
            t.writerows(rows)
    assert load(p) == [{k: str(v) for k, v in r.items()} for r in rows]


def packets(p, w):
    vec = p.read_bytes()
    assert len(vec) == 180 * (w + 1)
    result = []
    for i in range(0, len(vec), w + 1):
        x = vec[i + 1 : i + w + 1]
        assert vec[i] == 1 or (vec[i] == 0 and x == bytes(w))
        result.append(x if vec[i] else None)
    return result


def states(tag, L, policy):
    folder = OUT / tag
    history = load(folder / f"log{L}.csv")
    gaps = {j: "012345678" for j in range(20)}
    lengths = [0] * 20
    used = {"known"}
    attempts = 0
    for n in policy:
        expected = [j for j in range(20) if gaps[j]]
        if sum(map(len, gaps.values())) <= 3:
            break
        for i in range(5):
            used.add(f"r{i}_{n}")
        for j in expected:
            r = history[attempts]
            attempts += 1
            mask = "" if r["missing"] == "-" else r["missing"]
            assert mask == "".join(sorted(set(mask))) and set(mask) <= set(gaps[j])
            if tag == "stress":
                assert j == int(r["strip"]) and 9 - len(mask) == int(r["first"])
            else:
                assert (int(r["layer"]), int(r["j"]), int(r["passes"])) == (L, j, n)
                assert (
                    int(r["extra"]) == n - lengths[j]
                    and int(r["before"]) == 9 - len(gaps[j])
                    and int(r["after"]) == 9 - len(mask)
                )
            used.add(f"r{5 + j}_{n}")
            lengths[j] = n
            gaps[j] = mask
        if n == policy[0]:
            first = 180 - sum(map(len, gaps.values()))
    assert attempts == len(history)
    if tag != "stress":
        with np.load(folder / f"passes{L}.npz") as fp:
            assert set(fp.files) == used and fp["known"].shape == (5, 12, 1596)
            for key in used - {"known"}:
                u = fp[key]
                assert u.shape == (2, 24, 6384) and np.isfinite(u).all()
        assert len((folder / f"masks{L}.txt").read_text().splitlines()) == 25
    return first, gaps, lengths, attempts


def report(tag, rho, slow, policy):
    folder = OUT / tag
    rows = []
    for L, w in enumerate(WIDTHS):
        first, gaps, lengths, tries = states(tag, L, policy)
        before = packets(folder / f"decoded{L}.bin", w)
        after = packets(folder / f"boost{L}.bin", w)
        hist = list(map(int, (folder / f"clues{L}.txt").read_text().split()))
        assert (
            hist == sorted(hist, reverse=True)
            and hist[0] == before.count(None)
            and hist[-1] == after.count(None)
        )
        group = slow_outer.decode(after, 3, total=180, width=w)
        ref = (folder / f"file{L}.bin").read_bytes()
        assert len(ref) == 177 * w
        if rho == 0:
            assert (
                ref
                == (
                    HERE.parent / "robust_next/results/edge" / f"file{L}.bin"
                ).read_bytes()
            )
        else:
            assert ref != (OUT / "fast" / f"file{L}.bin").read_bytes()
        code = slow_outer.encode(
            [ref[i : i + w] for i in range(0, len(ref), w)], 3, total=180, width=w
        )
        for j, (x, y, z) in enumerate(zip(before, after, code, strict=True)):
            assert (x is None) == (str(j % 9) in gaps[j // 9])
            assert (x is None or x == y) and (y is None or y == z)
        assert (group is not None) == (hist[-1] <= 3)
        if group is not None:
            assert b"".join(group) == ref
        rows.append(
            dict(
                tag=tag,
                layer=L,
                initial=first,
                after_retries=180 - hist[0],
                accepted=180 - hist[-1],
                recovered=int(group is not None),
                verified_file_bytes=len(ref) if group else 0,
                passes=sum(lengths),
                max_passes=max(lengths),
                extra_visits=tries - 20,
            )
        )
    data = sum(r["passes"] for r in rows)
    pilots = sum(5 * r["max_passes"] for r in rows)
    paid = SECONDS * slow * SETS
    days = paid * 18 * data / 86400
    total = days + paid * pilots / 86400

    def count(key):
        return sum(r[key] for r in rows)

    x = dict(
        tag=tag,
        flashes=1 if tag == "stress" else 6,
        shared_variance=rho,
        row_error_nm=5 if tag == "return5" else 0,
        slow=slow,
        start=policy[0],
        initial=count("initial"),
        after_retries=count("after_retries"),
        after_soft=count("accepted"),
        groups=count("recovered"),
        verified_bytes=count("verified_file_bytes"),
        extra_visits=count("extra_visits"),
        avg_passes=data / 80,
        pass_speedup=2048 * 80 / (data * slow),
        payload_days=round(days, 5),
        with_pilots_days=round(total, 5),
        no_reuse_days=round(total * 2, 5),
        projected_MBps=round(CAP / 1e6 / 86400 / total, 5)
        if count("recovered") == 4
        else "-",
        sample_24_rows_sec=round(2 * SECONDS * slow * (data + pilots), 4),
    )
    return rows, x


def main():
    trials = [
        ("stress", 0, 32, [64]),
        ("fast", 0, 1, [16, 32, 64]),
        ("lean", 0, 1, [8, 16, 32, 64]),
        ("fresh", 0.1, 1, [16, 32, 64]),
        ("verify", 0.1, 1, [8, 16, 32, 64]),
        ("scout", 0, 1, [4, 6, 8, 16]),
        ("sprint", 0.1, 1, [4, 6, 8, 16]),
        ("turbo", 0.1, 1, [4, 6, 8, 16]),
        ("return5", 0.1, 1, [8, 16, 32, 64]),
    ]
    details = []
    summary = []
    for args in trials:
        rows, r = report(*args)
        details.extend(rows)
        summary.append(r)
    for L in range(4):
        for first, others in [
            ("fast", ("lean", "scout")),
            ("fresh", ("verify", "sprint")),
            ("verify", ("sprint", "turbo")),
            ("sprint", ("turbo",)),
            ("lean", ("scout",)),
        ]:
            for other in others:
                for x in ("file", "masks"):
                    key = f"{x}{L}." + ("txt" if x == "masks" else "bin")
                    assert (OUT / first / key).read_bytes() == (
                        OUT / other / key
                    ).read_bytes()
                with (
                    np.load(OUT / first / f"passes{L}.npz") as a,
                    np.load(OUT / other / f"passes{L}.npz") as b,
                ):
                    assert all(
                        np.array_equal(a[k], b[k]) for k in set(a.files) & set(b.files)
                    )
    for L in range(4):
        assert (
            len(
                {
                    (OUT / tag / f"file{L}.bin").read_bytes()
                    for tag in ("fast", "fresh", "return5")
                }
            )
            == 3
        )
    ck = load(OUT / "commands.csv")
    assert len(ck) == 3 * 4 * 2 * 7
    assert all(
        float(entry["relative_power"]) < 1
        and math.isclose(
            6 * float(entry["six_each"]) / float(entry["single"]),
            float(entry["relative_energy"]),
        )
        for entry in ck
    )
    filters = load(OUT / "fourier.csv")
    assert sum(int(r["checks"]) for r in filters) == 3064320
    assert all(0 <= float(x["max_error"]) < 1e-7 for x in filters)
    for tag in ("lean", "sprint", "return5"):
        timed = OUT / tag / "timing.csv"
        if timed.exists():
            for r in load(timed):
                assert r["tag"] == tag and int(r["verified_bytes"]) == 484980
                assert abs(484.98 / float(r["seconds"]) - float(r["kB_s"])) < 0.003
    write("layers", details)
    write("summary", summary)
    print(
        "Sets, projected GB, GB if retrained every group",
        SETS,
        CAP / 1e9,
        (AREA // 27) * 177 * sum(WIDTHS) / 1e9,
    )
    print("Data travel, data + pilots, no reuse, all in days")
    for r in summary:
        print(
            r["tag"],
            r["initial"],
            r["after_retries"],
            r["verified_bytes"],
            r["payload_days"],
            r["with_pilots_days"],
            r["no_reuse_days"],
        )
    print(
        "All accepted bytes, schedules, group outcomes and capacity arithmetic checked."
    )


if __name__ == "__main__":
    main()

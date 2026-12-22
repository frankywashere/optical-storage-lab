"""Verify the separately decoded file, the actual read requests and every interim acceptance."""

from audit import ROOT, read, expected, position, PER, packets
from pathlib import Path
import sys, hashlib, shutil, csv
import numpy as np

HERE = ROOT / "region_next"
DEST = HERE / "check"


def validate(loc, stock):
    summary = []
    allbytes = b""
    inputs = set()
    for L in range(4):
        src, encoded = expected(L, 18)
        original = b"".join(b"".join(row) for row in src)
        allbytes += original
        w = len(src[0][0])
        correct = [
            encoded[a][b]
            for a, b in (position(j, i, 18) for j in range(360) for i in range(9))
        ]

        # The two snapshots bracket the extra decoding step, taken before requesting more light.
        def before(name):
            v = (loc / f"{name}{L}.bin").read_bytes()
            assert len(v) == 3240 * (w + 1)
            out = []
            for q, t in enumerate(correct):
                a = q * (w + 1)
                x = v[a : a + 1 + w]
                assert x == bytes(1 + w) or x == b"\1" + t
                out.append(x[1:] if x[0] else None)
            return out

        begin = before("initial")
        after = before("assisted")
        last = packets(loc, L, w, 18)
        assert all(
            (x is None or x == y) and (y is None or y == z) and (z is None or z == t)
            for x, y, z, t in zip(begin, after, last, correct, strict=True)
        )
        gains = read(loc / f"gain{L}.csv")
        assert int(gains[0]["gaps"]) == begin.count(None) and int(
            gains[-1]["gaps"]
        ) == after.count(None)
        events = read(loc / f"trials{L}.csv")
        times = read(loc / f"times{L}.csv")
        p = 6 if L == 1 else 10
        assert [int(a["passes"]) for a in times] == [p, 14 if L == 1 else 20, 40][
            : len(times)
        ]
        assert [int(a["j"]) for a in events[:360]] == list(range(360))
        sizes = [0] * 180
        visits = 0
        state = [None] * 3240
        for stage, info in enumerate(times):
            n = int(info["passes"])
            current = [r for r in events if int(r["reads"]) == n]
            if stage == 1:
                state = after.copy()
            losses = [0] * 18
            for q, u in enumerate(state):
                if u is None:
                    losses[position(q // 9, q % 9, 18)[0]] += 1
            target = {
                q // 18
                for q, u in enumerate(state)
                if u is None and losses[position(q // 9, q % 9, 18)[0]] > 3
            }
            seen = {int(r["j"]) // 2 for r in current}
            assert len(seen) == int(info["pairs"]) and seen == target
            if stage:
                visits += len(seen)
            for r in current:
                j = int(r["j"])
                assert int(r["extra"]) == n - sizes[j // 2]
                assert int(r["previous"]) == 9 - state[9 * j : 9 * j + 9].count(None)
                for i in range(9):
                    q = 9 * j + i
                    if str(i) in r["gaps"]:
                        assert state[q] is None
                    else:
                        state[q] = correct[q]
            if not stage:
                assert state == begin
            assert state.count(None) == int(info["missing"])
            for i in seen:
                sizes[i] = n
            inputs.update(f"v{L}_{i}_{n}.npy" for i in list(range(-5, 0)) + list(seen))
        inputs.add(f"label{L}.npy")
        assert (after if len(times) == 1 else state) == last
        bad = [0] * 18
        for q, t in enumerate(last):
            if t is None:
                bad[position(q // 9, q % 9, 18)[0]] += 1
        assert max(bad) <= 3
        summary.append(
            dict(
                layer=L,
                first=3240 - begin.count(None),
                software=3240 - after.count(None),
                retry_pairs=visits,
                before_repair=3240 - last.count(None),
                group_repairs=last.count(None),
                worst=max(bad),
                visits=2 * sum(sizes),
                pilot_visits=5 * max(sizes),
                bytes=len(original),
            )
        )
    assert len(allbytes) == 8729640 and (loc / "recovered.bin").read_bytes() == allbytes
    for fname in sorted(inputs):
        a = np.load(stock / fname, mmap_mode="r")
        assert a.shape == (
            (5, 12, 1596) if fname.startswith("label") else (2, 24, 6384)
        )
        assert np.isfinite(a).all()

    def total(k):
        return sum(a[k] for a in summary)

    print(
        "Recovered bytes", len(allbytes), "sha256", hashlib.sha256(allbytes).hexdigest()
    )
    print(
        "First, software, pairs revisited, before group repair, group repairs",
        *(
            total(k)
            for k in (
                "first",
                "software",
                "retry_pairs",
                "before_repair",
                "group_repairs",
            )
        ),
    )
    print(
        "Reads per data row",
        total("visits") / 1440,
        "days",
        PER * total("visits"),
        PER * (total("visits") + total("pilot_visits")),
        PER * (total("visits") + 2 * total("pilot_visits")),
    )
    print(
        "Verified first, assisted and final packets, schedule and file from",
        len(inputs),
        "arrays",
    )
    return inputs, summary


def save(work, dest, stock, files, rows):
    dest.mkdir(exist_ok=True)
    for f in work.iterdir():
        if f.is_file():
            shutil.copyfile(f, dest / f.name)
    write_rows(dest, rows)
    rec = HERE / "recording"
    rec.mkdir(exist_ok=True)
    for f in sorted(files):
        if (rec / f).exists():
            assert (rec / f).read_bytes() == (stock / f).read_bytes()
        else:
            shutil.copyfile(stock / f, rec / f)


def write_rows(dest, rows):
    with (dest / "report.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["save"]:
        files = set()
        stock = HERE / "scratch/range5"
        for trial, dest in (("blind5", DEST), ("quick5", HERE / "fast")):
            work = HERE / "scratch" / trial
            obs, rows = validate(work, stock)
            save(work, dest, stock, obs, rows)
            files.update(obs)
        assert {p.name for p in (HERE / "recording").iterdir()} == files
    elif len(sys.argv) == 2:
        validate(Path(sys.argv[1]), HERE / "recording")
    else:
        assert len(sys.argv) == 1
        files = set()
        for loc in [DEST, HERE / "fast"]:
            print(loc.name)
            obs, rows = validate(loc, HERE / "recording")
            files.update(obs)
            assert read(loc / "report.csv") == [
                {k: str(v) for k, v in r.items()} for r in rows
            ]
        assert {p.name for p in (HERE / "recording").iterdir()} == files
        print("Distinct arrays across both schedules", len(files))

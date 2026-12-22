"""Check every acceptance, replay the read scheduler and recover the groups again."""

from pathlib import Path
import sys, hashlib, csv
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from region_next.audit import expected, position, W, PER, CAP, read, slow_outer


@lru_cache(maxsize=4)
def originals(L):
    src, blocks = expected(L, 18)
    keys = [position(q // 9, q % 9, 18) for q in range(3240)]
    return b"".join(b"".join(v) for v in src), [blocks[a][b] for a, b in keys], keys


def check_layer(loc, L, mode):
    three = mode == "three"
    source, truth, keys = originals(L)
    w = W[L]

    def snap(name):
        z = (loc / name).read_bytes()
        assert len(z) == 3240 * (1 + w)
        out = []
        for i, ref in enumerate(truth):
            t = z[i * (w + 1) : (i + 1) * (w + 1)]
            assert t == bytes(1 + w) or t == b"\1" + ref, (L, name, i)
            out.append(t[1:] if t[0] else None)
        return out

    def body(v):
        groups = [[None] * 180 for _ in range(18)]
        for x, (a, b) in zip(v, keys, strict=True):
            groups[a][b] = x
        return groups

    def gaps(v):
        return [x.count(None) for x in body(v)]

    trials = read(loc / f"trials{L}.csv")
    hist = read(loc / f"times{L}.csv")
    stages = sorted(set(int(r["passes"]) for r in hist))
    seq = (
        [64, 144]
        if three
        else (
            [(8, 6, 10, 8)[L], (14, 12, 16, 14)[L], 32]
            if mode == "short"
            else [(10, 6, 10, 10)[L], (20, 14, 20, 20)[L], 32]
        )
    )
    if mode in ("staged", "steady"):
        first = ((8, 6, 10, 8) if mode == "staged" else (10, 6, 12, 10))[L]
        seq = [first, first + 2, first + 6, 30]
    assert stages == seq[: len(stages)] and stages
    state = [None] * 3240
    levels = [0] * 180
    extra = 0
    inputs = set()
    for stage, n in enumerate(stages):
        requests = [r for r in trials if int(r["reads" if three else "passes"]) == n]
        s = gaps(state)
        need = {q // 18 for q, x in enumerate(state) if x is None and s[keys[q][0]] > 3}
        assert need and {int(r["j"]) // 2 for r in requests} == need
        assert [int(r["j"]) for r in requests] == [
            j for j in range(360) if j // 2 in need and None in state[j * 9 : j * 9 + 9]
        ]
        if stage:
            extra += len(need)
        before = snap(f"before{L}_{n}.bin")
        after = snap(f"after{L}_{n}.bin")
        assert all(
            (x is None or x == y) and (y is None or y == z)
            for x, y, z in zip(state, before, after, strict=True)
        )
        assert all(
            y == x for q, (x, y) in enumerate(zip(state, before)) if q // 18 not in need
        )
        for r in requests:
            j = int(r["j"])
            part = slice(j * 9, j * 9 + 9)
            assert int(r["extra"]) == n - levels[j // 2]
            assert int(r["previous" if three else "prior"]) == 9 - state[part].count(
                None
            )
            assert (9 - int(r["correct"]) if three else int(r["left"])) == before[
                part
            ].count(None)
        for i in need:
            levels[i] = n
        inputs.update(f"v{L}_{k}_{n}.npy" for k in list(range(-5, 0)) + list(need))
        trace = [r for r in hist if int(r["passes"]) == n]
        if three:
            assert (
                len(trace) == 1
                and int(trace[0]["pairs"]) == len(need)
                and int(trace[0]["missing"]) == before.count(None)
            )
            records = read(loc / f"gain{L}_{n}.csv")
            series = [int(r["gaps"]) for r in records]
        else:
            series = [int(r["missing"]) for r in trace]
        assert (
            series[0] == before.count(None)
            and series[-1] == after.count(None)
            and series == sorted(series, reverse=True)
        )
        if not stage:
            initial = 3240 - before.count(None)
            assisted = 3240 - after.count(None)
        state = after
    assert state == snap(f"packets{L}.bin")
    assert max(gaps(state)) <= 3 or len(stages) == len(seq)
    groups = body(state)
    decoded = [slow_outer.decode(row, 3, total=180, width=w) for row in groups]
    for a, result in enumerate(decoded):
        if result is not None:
            assert b"".join(result) == source[a * 177 * w : (a + 1) * 177 * w]
        else:
            assert groups[a].count(None) > 3
    n_ok = 18 - decoded.count(None)
    if n_ok == 18:
        assert (loc / f"recovered{L}.bin").read_bytes() == source
    if three:
        assert (loc / f"source{L}.bin").read_bytes() == source
    return dict(
        run=loc.name,
        layer=L,
        initial=initial,
        assisted=assisted,
        revisited_pairs=extra,
        accepted=3240 - state.count(None),
        worst_group_loss=max(gaps(state)),
        repaired=sum(row.count(None) for row in groups if row.count(None) <= 3),
        groups=n_ok,
        verified_bytes=n_ok * 177 * w,
        data_visits=2 * sum(levels),
        pilot_visits=5 * max(levels),
    ), inputs


def verify(loc, mode):
    parts = [check_layer(loc, L, mode) for L in range(4)]
    rows = [p[0] for p in parts]
    files = set().union(*(p[1] for p in parts))
    ref = b"".join(originals(L)[0] for L in range(4))
    assert len(ref) == 8729640 and len(ref) * 54436 == CAP == 475206683040
    total = {
        k: sum(r[k] for r in rows)
        for k in rows[0]
        if k not in ["layer", "run", "worst_group_loss"]
    }
    data = total["data_visits"]
    pilots = total["pilot_visits"]
    whole = total["groups"] == 72
    digest = "-"
    if whole:
        assert (
            b"".join((loc / f"recovered{L}.bin").read_bytes() for L in range(4)) == ref
        )
        if mode != "three":
            assert (loc / "recovered.bin").read_bytes() == ref
        digest = hashlib.sha256(ref).hexdigest()
    summary = dict(
        run=loc.name,
        **total,
        mean_reads=round(data / 1440, 5),
        worst_group_loss=max(r["worst_group_loss"] for r in rows),
        days=round(PER * (data + pilots), 6),
        days_separate_pilots=round(PER * (data + 2 * pilots), 6),
        sha256=digest,
    )
    print(summary)
    return rows, summary, files


def table(name, rows, build):
    p = HERE / f"{name}.csv"
    if build:
        with p.open("w") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    assert read(p) == [{k: str(v) for k, v in r.items()} for r in rows]


def check():
    if len(sys.argv) == 3:
        verify(Path(sys.argv[1]), sys.argv[2])
        return
    build = sys.argv[1:] == ["build"]
    rows = []
    summaries = []
    allfiles = set()
    timings = []
    for tag, mode in [
        ("three", "three"),
        ("first5", "short"),
        ("staged", "staged"),
        ("cpu", "steady"),
        ("gpu", "steady"),
        ("gpufirst", "steady"),
    ]:
        loc = HERE / tag
        partial, summary, files = verify(loc, mode)
        assert summary["groups"] == 72
        rows += partial
        summaries.append(summary)
        if mode == "three":
            assert (
                b"".join((loc / f"recovered{i}.bin").read_bytes() for i in range(4))
                == (loc / "recovered.bin").read_bytes()
            )
        else:
            allfiles.update(files)
        if mode == "steady":
            log = (loc / "replay.txt").read_text().splitlines()
            assert log[-1].startswith("elapsed ")
            wall = float(log[-1].split()[-1])
            assert wall >= max(
                float(read(loc / f"times{L}.csv")[-1]["elapsed_s"]) for L in range(4)
            )
            assert not any(r.startswith("synthesizing") for r in log)
            assert sum(r.startswith("native") and r.endswith("True") for r in log) >= 4
            devices = [r for r in log if r.startswith("metal ")]
            if tag.startswith("gpu"):
                assert len(devices) == 4 and {
                    int(r.split()[1]) for r in devices
                } == set(range(4))
                for item in devices:
                    L = int(item.split()[1])
                    assert list(map(int, item.split()[-3:])) == (
                        [680, 616, 20495] if L == 1 else [692, 520, 20639]
                    )
            else:
                assert not devices
            timings.append(
                dict(
                    run=tag,
                    seconds=round(wall, 4),
                    bytes=8729640,
                    kB_per_s=round(8729.64 / wall, 3),
                    linear_days=round(54436 * wall / 86400, 3),
                    factor_to_scan=round(54436 * wall / 86400 / summary["days"], 2),
                )
            )
    loc = HERE / "views"
    extra = allfiles - {
        p.name for p in (ROOT / "region_next" / "recording").glob("v*.npy")
    }
    assert {p.name for p in loc.glob("*.npy")} == extra
    for p in loc.glob("*.npy"):
        x = np.load(p, mmap_mode="r")
        assert (
            x.shape == (2, 24, 6384) and x.dtype == np.float32 and np.isfinite(x).all()
        )
    print("Additional averaged views", len(extra))
    table("timing", timings, build)
    print(timings)
    table("layers", rows, build)
    table("summary", summaries, build)
    print(
        "Verified recovery, layer geometry, scan schedule and packet decisions for each stage."
    )


if __name__ == "__main__":
    check()

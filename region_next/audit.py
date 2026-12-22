"""Rebuild the input, check every accepted packet and reconstruct all recovered files independently."""

import csv, math, hashlib, sys
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "region_next/results"
sys.path.insert(0, str(ROOT))
import slow_outer

W = (688, 676, 688, 688)
STRIPS = sum(
    math.floor(math.tau * r / (1596 * 143))
    for r in range(24_000_000, 58_000_001 - 1920, 1920)
)
S = STRIPS // 367
CAP = S * 18 * 177 * sum(W)
PER = S * (12 * 1596 * 143e-9 / 3.845) / 86400
assert CAP == 475206683040


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(name, rows):
    path = OUT / f"{name}.csv"
    if sys.argv[1:] == ["build"]:
        with path.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    assert read(path) == [{k: str(v) for k, v in row.items()} for row in rows]


def position(j, i, n):
    if n == 1:
        return 0, 9 * j + i
    return ((i * 2 + 6 * (j // 120)) % 18 + j % 2, 60 * (j // 120) + (j % 120) // 2)


@lru_cache(maxsize=8)
def expected(L, n):
    w = W[L]
    seed = (16570000 if n == 18 else 15190000) + (140, 141, 152, 255)[L]
    rng = np.random.default_rng([seed, 1228])
    src = [[rng.bytes(w) for _ in range(177)] for _ in range(n)]
    blocks = [slow_outer.encode(row, 3, total=180, width=w) for row in src]
    assert {position(j, i, n) for j in range(20 * n) for i in range(9)} == {
        (a, b) for a in range(n) for b in range(180)
    }
    return src, blocks


def packets(folder, L, w, n):
    b = (folder / f"packets{L}.bin").read_bytes()
    assert len(b) == 180 * n * (w + 1)
    result = []
    for p in range(0, len(b), w + 1):
        x = b[p + 1 : p + 1 + w]
        assert b[p] == 1 or (b[p] == 0 and x == bytes(w))
        result.append(x if b[p] else None)
    return result


def layer(tag, L):
    folder = OUT / tag
    base, _, stage = tag.partition("-")
    parent = OUT / base
    n = 18 if base.startswith("range") else 1
    w = W[L]
    src, tx = expected(L, n)
    u = b"".join(b"".join(a) for a in src)
    assert u == (folder / f"source{L}.bin").read_bytes()
    truth = [
        tx[a][b]
        for a, b in (position(j, i, n) for j in range(n * 20) for i in range(9))
    ]
    first = 0
    prev = packets(parent, L, w, n)
    after = packets(folder, L, w, n)
    assert all(p is None or p == t for p, t in zip(prev, truth, strict=True))
    rows = read(parent / f"trials{L}.csv")
    ideal = base.startswith("ideal")
    flags = [set(range(9)) for _ in range(20 * n)]
    seen = {}
    counts = read(parent / f"times{L}.csv")
    if stage.isnumeric():
        counts = counts[: int(stage)]
    visits = 0
    previous = 0
    for k, c in enumerate(counts):
        p = 0 if ideal else int(c["passes"])
        if k:
            assert p > previous
        pairs = set()
        for r in rows:
            if not ideal and int(r["reads"]) != p:
                continue
            j = int(r["j"])
            assert int(r["layer"]) == L and j < len(flags)
            rest = set(map(int, r["gaps"].replace("-", "")))
            assert rest <= flags[j] and len(rest) + int(r["correct"]) == 9
            if not ideal:
                assert int(r["previous"]) == 9 - len(flags[j])
                assert int(r["extra"]) == p - seen.get(j // 2, 0)
            pairs.add(j // 2)
            flags[j] = rest
        if not k:
            assert len(pairs) == 10 * n
        if not ideal:
            assert len(pairs) == int(c["pairs"])
        for b in pairs:
            seen[b] = p
        if k:
            visits += len(pairs)
        previous = p
        losses = [0] * n
        for j, mask in enumerate(flags):
            for i in mask:
                losses[position(j, i, n)[0]] += 1
        assert sum(losses) == int(c["missing"])
        if not k:
            first = n * 180 - sum(losses)
        if not ideal:
            assert max(losses) == int(c["max_loss"])
            assert sum(v <= 3 for v in losses) == int(c["recoverable"])
    initial_gaps = sum(map(len, flags))
    if stage:
        seq = read(folder / f"gain{L}.csv")
        hist = [int(r["gaps"]) for r in seq]
        assert (
            hist == sorted(hist, reverse=True)
            and hist[0] == initial_gaps
            and hist[-1] == after.count(None)
        )
    groups = [[None] * 180 for _ in range(n)]
    for idx, (x, t) in enumerate(zip(after, truth, strict=True)):
        j, i = divmod(idx, 9)
        if i not in flags[j]:
            assert x == prev[idx] == t
        elif not stage:
            assert x is None
        assert x is None or x == t
        a, b = position(j, i, n)
        groups[a][b] = x
    fixed = [slow_outer.decode(row, 3, total=180, width=w) for row in groups]
    for j, r in enumerate(fixed):
        assert (r is not None) == (groups[j].count(None) <= 3)
        assert r is None or r == src[j]
    accepted = n * 180 - after.count(None)
    file = folder / f"recovered{L}.bin"
    if None not in fixed:
        assert file.read_bytes() == u
    else:
        assert not file.exists()
    return dict(
        run=tag,
        layer=L,
        first=first,
        after_scans=n * 180 - initial_gaps,
        accepted=accepted,
        repairs=sum(
            row.count(None) for row, rec in zip(groups, fixed) if rec is not None
        ),
        max_gaps=max(row.count(None) for row in groups),
        groups=n - fixed.count(None),
        bytes=sum(177 * w for a in fixed if a is not None),
        extra_pairs=visits,
        pass_strips=sum(seen.values()) * 2,
        max_reads=max(seen.values()),
    )


def main():
    runs = [
        d.name
        for d in sorted(OUT.iterdir())
        if d.is_dir() and (d / "packets0.bin").exists()
    ]
    rows = []
    details = []
    for tag in runs:
        n = 18 if tag.startswith("range") else 1
        here = [layer(tag, L) for L in range(4)]
        details.extend(here)

        def total(k):
            return sum(d[k] for d in here)

        decoded = total("groups") == 4 * n
        h = (
            hashlib.sha256(
                b"".join(
                    (OUT / tag / f"recovered{L}.bin").read_bytes() for L in range(4)
                )
            ).hexdigest()
            if decoded
            else "-"
        )
        slow = 16 if tag.startswith("slow") else 1
        data = total("pass_strips") * (18 // n)
        pilots = total("max_reads") * 5
        days = PER * slow * (data + pilots)
        rows.append(
            dict(
                run=tag,
                pulses=int(tag.split("-")[0][-1]),
                packets=n * 720,
                first=total("first"),
                after_scans=total("after_scans"),
                accepted=total("accepted"),
                repaired=total("repairs"),
                groups=total("groups"),
                of=4 * n,
                verified_bytes=total("bytes"),
                intact=int(decoded),
                retry_pairs=total("extra_pairs"),
                mean_passes=round(data / 1440, 4),
                max_passes=max(d["max_reads"] for d in here),
                days=round(days, 5) if days else "-",
                days_separate_pilots=round(PER * slow * (data + 2 * pilots), 5)
                if days
                else "-",
                sha256=h,
            )
        )
    for L in range(4):
        row = read(OUT / f"row-4-{L}.csv")
        assert len(row) == 20 and [int(v["j"]) for v in row] == list(range(20))
        assert all(
            int(v["layer"]) == L
            and int(v["flashes"]) == 4
            and int(v["correct"]) in range(10)
            for v in row
        )
    table("layers", details)
    table("summary", rows)
    print(
        "Projected decimal GB under standard area convention",
        CAP / 1e9,
        "with separate training neighbours",
        STRIPS // 372 * 18 * 177 * sum(W) / 1e9,
    )
    print(
        "Run, first, after rereads, after software retries, groups, verified bytes, scan days"
    )
    for r in rows:
        print(
            *(
                r[k]
                for k in [
                    "run",
                    "first",
                    "after_scans",
                    "accepted",
                    "groups",
                    "verified_bytes",
                    "days",
                ]
            )
        )
    print(
        "Checked all stages, addresses, accepted data against regenerated source, group results and timing calculations."
    )


if __name__ == "__main__":
    main()

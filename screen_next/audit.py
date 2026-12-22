"""Reconstruct the checked packet bytes from File C. Verify the paired strip records."""

import csv
import hashlib
import statistics
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "rapid_next" / "results" / "return5"
STRIPS = (0, 9, 18)
LAYERS = (0, 1, 2, 3)
READS = (8, 16)
PULSES = range(1, 7)
WIDTHS = (688, 676, 688, 688)
SEEDS = (13510140, 13510141, 13510152, 13510255)


def load(name):
    with name.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(packets):
    return hashlib.sha256(b"".join(packets)).hexdigest()


def records():
    raw = [(REF / f"file{L}.bin").read_bytes() for L in LAYERS]
    masks = [(REF / f"masks{L}.txt").read_text().splitlines() for L in LAYERS]
    assert sum(map(len, raw)) == 484980
    assert 9 * len(STRIPS) * sum(WIDTHS) == 73980
    for data, w in zip(raw, WIDTHS, strict=True):
        assert len(data) == 177 * w
    rows = {}
    for r in load(HERE / "results.csv"):
        n, L, k, j = key = tuple(int(r[x]) for x in ("pulses", "layer", "reads", "j"))
        assert key not in rows
        rows[key] = r
        assert int(r["seed"]) == SEEDS[L]
        assert int(r["pitch"]) == 143
        w = WIDTHS[L]
        assert int(r["width"]) == w
        assert int(r["wrong"]) == 0 and int(r["pilot_slips"]) == int(r["slips"]) == 0
        assert 0 < float(r["command_min"]) < float(r["command_max"])
        assert 0 < float(r["bit_score"]) <= 1 and 0 <= int(r["rounds"]) <= 32
        assert len(bytes.fromhex(r["mask"])) == 32
        if n == 6:
            assert r["mask"] == masks[L][j + 5]
        lost = [] if r["missing"] == "-" else list(map(int, r["missing"]))
        assert lost == sorted(set(lost)) and all(0 <= i <= 8 for i in lost)
        assert 9 - len(lost) == int(r["accepted"])
        # All three strips are in the systematic portion, before the three final repair packets.
        packets = [
            (L * 1000000 + i).to_bytes(4, "big") + raw[L][i * w : (i + 1) * w]
            for i in range(j * 9, j * 9 + 9)
        ]
        assert digest(packets) == r["source"]
        assert (
            digest([u for i, u in enumerate(packets) if i not in lost])
            == r["recovered"]
        )
    assert set(rows) == set(product(PULSES, LAYERS, READS, STRIPS))
    for L, j in product(LAYERS, STRIPS):
        for n in PULSES:
            assert rows[n, L, 8, j]["mask"] == rows[n, L, 16, j]["mask"]
        assert len({rows[n, L, 8, j]["mask"] for n in PULSES}) == 6
    for n, L in product(PULSES, LAYERS):
        for col in ("command_min", "command_max"):
            assert len({rows[n, L, k, j][col] for k, j in product(READS, STRIPS)}) == 1
    return rows


def summarize(rows):
    table = []
    for n, k in product(PULSES, READS):
        group = [rows[n, L, k, j] for L, j in product(LAYERS, STRIPS)]
        scores = [float(r["bit_score"]) for r in group]
        perlayer = [
            sum(int(rows[n, L, k, j]["accepted"]) for j in STRIPS) for L in LAYERS
        ]
        row = dict(
            pulses=n,
            reads=k,
            attempted=9 * len(group),
            accepted=sum(perlayer),
            wrong=0,
            complete_strips=sum(int(r["accepted"]) == 9 for r in group),
            mean_bit_score=f"{statistics.fmean(scores):.6f}",
            min_bit_score=f"{min(scores):.6f}",
            **{f"layer{L}": x for L, x in enumerate(perlayer)},
        )
        table.append({x: str(y) for x, y in row.items()})
    return table


def main():
    assert sys.argv[1:] in ([], ["--write"])
    rows = records()
    table = summarize(rows)
    if sys.argv[1:]:
        with (HERE / "summary.csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=table[0])
            out.writeheader()
            out.writerows(table)
    assert load(HERE / "summary.csv") == table
    with (HERE / "summary.csv").open() as output:
        print(output.read().rstrip())
    print(
        "Checked all 144 strip records, the byte digests for every accepted packet set, paired masks and the six-pulse File C control."
    )


if __name__ == "__main__":
    main()

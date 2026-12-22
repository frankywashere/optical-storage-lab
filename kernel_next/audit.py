"""Audit recorded paired trials and the accepted bytes against the existing file replay."""

from hashlib import sha256
import csv, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRIPS = (0, 73, 142, 215, 286, 359)


def read(name):
    with (HERE / name).open() as fp:
        return list(csv.DictReader(fp))


def main():
    rows = read("paired.csv")
    seen = set()
    for row in rows:
        L, j = int(row["layer"]), int(row["strip"])
        assert L in range(4) and j in STRIPS
        seen.add((L, j))
        assert int(row["entries"]) == 12 * 1596 * 8 and int(row["different"]) == 0
        for k in ("reference_s", "vector_s"):
            t = float(row[k])
            assert math.isfinite(t) and t > 0
    assert seen == {(L, j) for L in range(4) for j in STRIPS}
    for L in range(4):
        ids = [int(q["index"]) for q in rows if int(q["layer"]) == L]
        assert ids == list(range(len(ids)))
    expected = []
    for L, w in enumerate([688, 676, 688, 688]):
        data = (HERE.parent / "region_next" / "check" / f"initial{L}.bin").read_bytes()
        assert len(data) == 3240 * (w + 1)
        for j in STRIPS:
            for i in range(9):
                start = (9 * j + i) * (w + 1)
                if not data[start]:
                    continue
                address = (L * 1000000 + 9 * j + i).to_bytes(4, "big")
                payload = data[start + 1 : start + w + 1]
                expected.append(
                    dict(
                        layer=str(L),
                        strip=str(j),
                        lane=str(i),
                        digest=sha256(address + payload).hexdigest(),
                    )
                )
    assert expected == read("accepted.csv")
    ref = sum(float(r["reference_s"]) for r in rows)
    opt = sum(float(r["vector_s"]) for r in rows)
    print(f"Paired time {ref:.6f} s vs {opt:.6f} s, factor {ref / opt:.3f}.")
    print(
        "Identical entries",
        len(rows) * 12 * 1596 * 8,
        "in",
        len(rows),
        "updates, accepted packets checked",
        len(expected),
    )


if __name__ == "__main__":
    main()

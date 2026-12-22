"""Repeat the two reduced-capacity layouts without changing the probe policy."""

from dataclasses import replace, asdict
from pathlib import Path
import sys
import json
import numpy as np
from calib_confirm import (
    closest,
    adjust,
    redundancy,
    ladder,
    from_ladder,
    train,
    capture,
    recover,
)
from calib_files import design, getdata, OUT, execute
from drive_write import Design


def audit(arg):
    m, gb, block, kind = arg
    d = adjust(design(gb, m["layer"]), 64, False)
    start = 21_000_000 + gb * 100 + 100_000 * d.layer + block * 1000
    if kind == "missing":
        d = replace(d, land_gain=0.0)
    elif kind == "bias":
        d = replace(d, land_gain=1.05)
    future = dict(m)
    if kind == "drift":
        future["gain"] *= 1.01
    n = 48 if kind in ["nominal", "counterexample"] else 8
    with redundancy(64):
        p, goals = from_ladder(d, ladder(d, m, start))
        rx = train(d, records=[capture(d, m, p, start + 1)])
        items = []
        for seed in range(start + 2, start + 2 + n):
            s, _, files, bits = capture(d, future, p, seed)
            pred, output, retries = recover(d, rx, s)
            items.append(
                dict(
                    seed=seed,
                    ok=output == files,
                    errors=int((pred != bits).sum()),
                    retries=retries,
                )
            )
    return dict(
        id=m["id"],
        layer=d.layer,
        base=gb,
        block=block,
        kind=kind,
        success=sum(i["ok"] for i in items),
        n=n,
        trials=items,
    )


def run():
    tasks = []
    for m in closest():
        for gb in (180, 225):
            for block in (1, 2, 3):
                tasks.append((m, gb, block, "nominal"))
            tasks.append((m, gb, 1, "drift"))
            if gb == 225:
                for kind in ("missing", "bias"):
                    tasks.append((m, gb, 1, kind))
    materials = {m["id"]: m for m in getdata()}
    old = json.loads((OUT / "population.json").read_text())
    for gb in (180, 225):
        worst = min(
            [r for r in old if r["base"] == gb], key=lambda r: (r["passes"], -r["ber"])
        )
        tasks.append((materials[worst["id"]], gb, 4, "counterexample"))
    a = execute(tasks, "audit", audit)
    for gb in (180, 225):
        for kind in ("nominal", "counterexample", "missing", "bias", "drift"):
            b = [r for r in a if r["base"] == gb and r["kind"] == kind]
            if b:
                print(
                    gb,
                    kind,
                    sum(r["success"] for r in b),
                    sum(r["n"] for r in b),
                    [r["success"] for r in b],
                    flush=True,
                )


def save():
    # Archive one redo of an actual held-out patch. No payload or seed in
    # the decoder archive. Selection tests the confidence-ranked retry logic.
    runs = json.loads((OUT / "repeat.json").read_text())
    r = next(
        t for t in runs if t["base"] == 180 and t["checks"] == 64 and t["layer"] == 2
    )
    chosen = next(t for t in r["trials"] if t["ok"] and not t["hard"])
    start = r["trials"][0]["seed"] - 2
    m = next(m for m in getdata() if m["id"] == r["id"])
    d = adjust(design(180, 2), 64, False)
    with redundancy(64):
        p, _ = from_ladder(d, ladder(d, m, start))
        rx = train(d, records=[capture(d, m, p, start + 1)])
        s, _, files, bits = capture(d, m, p, chosen["seed"])
        np.savez_compressed(
            OUT / "signal.npz", signal=s, design=json.dumps(asdict(d)), **rx
        )
        (OUT / "source.bin").write_bytes(b"".join(files))
        print("saved", chosen)


def replay(src, dest):
    with np.load(src, allow_pickle=False) as archive:
        d = Design(**json.loads(str(archive["design"])))
        with redundancy(d.check):
            _, files, retries = recover(d, archive, archive["signal"])
    if None in files:
        raise ValueError("Failed to recover all files")
    Path(dest).write_bytes(b"".join(files))
    return retries


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
        save()
        print(replay(OUT / "signal.npz", OUT / "recovered.bin"))
        assert (OUT / "source.bin").read_bytes() == (OUT / "recovered.bin").read_bytes()
    else:
        print(replay(sys.argv[1], sys.argv[2]))

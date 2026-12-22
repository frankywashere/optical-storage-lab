"""Single-model stress test. Run python3 -B slow_rescue.py to reproduce."""

from dataclasses import replace
import json
from multiprocessing import get_context
import numpy as np
import slow_read as read
from calib_files import getdata

DEFAULT = 3.5
WIDTHS = (DEFAULT, 3.0, 4.0, 4.5, 5.0, 7.5, 10.0, 12.0, 15.0)
COUNTS = (16,)


def trial(args):
    width, seed, n = args
    m = next(row for row in getdata() if row["id"] == 275)
    d = replace(
        read.config(m, 160, 1.9225, 0.02, fine=True, width=width), read_speed=1.9225
    )
    try:
        p, filters, field = read.settings(
            d, m, seed, edge=5.0, counts=COUNTS, retarget=True
        )
    except (IndexError, ValueError) as exc:
        return dict(width=width, seed=seed, invalid=str(exc))
    trials = []
    for i in range(n):
        payload = np.random.default_rng([seed, 214, i]).bytes(read.codec.B)
        marks = read.codec.write(payload)
        mask = read.burned(
            d, field(i + 2), p, marks, seed + 2 + i, read.change("skew", i)
        )
        trace = next(read.scans(d, mask, seed + 2 + i, counts=COUNTS))
        z = read.estimate(d, filters[0], trace)
        labels = np.rint(read.codec.centers(z, "balanced")).clip(0, 7).astype("u1")
        errors = int(
            np.count_nonzero(
                read.codec.GBITS[labels] != read.codec.GBITS[marks.ravel()]
            )
        )
        ans, method = read.codec.read(z)
        trials.append(
            dict(
                i=i,
                ok=ans == payload,
                wrong=ans is not None and ans != payload,
                bit_errors=errors,
                method=method,
            )
        )
    return dict(
        width=width,
        seed=seed,
        powers=p.tolist(),
        threshold_rms=float(np.std(field(0)["threshold"])),
        trials=trials,
        exact=sum(t["ok"] for t in trials),
        wrong=sum(t["wrong"] for t in trials),
        mean_errors=sum(t["bit_errors"] for t in trials) / n,
    )


def report(rows):
    for row in rows:
        if "invalid" in row:
            print(row)
        else:
            print(
                row["width"],
                row["exact"],
                len(row["trials"]),
                row["wrong"],
                round(row["mean_errors"], 2),
                flush=True,
            )


def main():
    with get_context("spawn").Pool(2) as pool:
        screen = pool.map(trial, [(w, 119275000, 6) for w in WIDTHS], chunksize=1)
        report(screen)
        # Best alternative by exact file matches, then mean raw bit errors.
        candidates = [r for r in screen if r["width"] != DEFAULT and "invalid" not in r]
        alternative = min(candidates, key=lambda r: (-r["exact"], r["mean_errors"]))[
            "width"
        ]
        confirm = pool.map(trial, [(w, 120275000, 16) for w in (DEFAULT, alternative)])
        report(confirm)
    result = dict(
        model=275,
        pitch_nm=160,
        speed_m_s=1.9225,
        noise=0.02,
        edge_nm=5.0,
        case="skew",
        reads=16,
        fine=True,
        retarget=True,
        alternative=alternative,
        screen=screen,
        confirm=confirm,
    )
    read.OUT.mkdir(exist_ok=True)
    (read.OUT / "rescue.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

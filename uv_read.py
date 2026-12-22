"""Offline reader sensitivity only. Change the read wavelength, hold the marks fixed."""

import csv
import json
from pathlib import Path
from multiprocessing import get_context
import drive_channel as optics
import zigzag as z

OUT = Path(__file__).resolve().parent / "uv_results"


def select(wl, na=0.85):
    optics.WL = wl
    optics.NA = na
    optics.coefficient.cache_clear()
    optics.pupil.cache_clear()
    z.channel.cache_clear()


def screen():
    data = []
    for p in [77.0, 62.25, 58.0, 31.125]:
        for w in [
            405,
            385,
            380,
            375,
            365,
            355,
            343,
            325,
            308,
            280,
            266,
            257,
            248,
            213,
            193,
        ]:
            select(w)
            d = z.geometry(0, p)
            q = z.known(0)
            img = z.perfect(d, q)
            _, diag = z.solve(d, img[None, :])
            data.append(
                dict(
                    nm=w,
                    spot_fwhm=0.514 * w / 0.85,
                    pitch=p,
                    gb=z.budget(p)["gb"],
                    **diag,
                )
            )
    select(405)
    with (OUT / "screen.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    return data


def run():
    OUT.mkdir(exist_ok=True)
    for r in screen():
        if r["pitch"] == 62.25:
            print(r["nm"], r["gb"], r["lost"], r["min_rel"], flush=True)
    rows = []
    for w in (355, 380, 405, 325):
        with get_context("spawn").Pool(3, initializer=select, initargs=(w,)) as pool:
            row = z.trial(pool, "rectangle", 62.25, 16, 1000000000)
            rows.append(dict(wavelength_nm=w, **row))
            (OUT / "read.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    run()

"""A bounded search, with a finite lattice and an independent set of challenge cases."""

from dataclasses import asdict, replace
import json
from itertools import product
from drive_write import Design, program, OUT, OPC, N, reference
from drive_channel import train, test, capture, electrons
from shape_parity import protection


def plan(gb, bits, speed, width, top, check=32, **kw):
    a = Design(bits=bits, speed=speed, width=width, top=top, check=check, **kw)
    pitch = a.pitch * a.gb / gb
    read = max(5.0, 10.5 * pitch / (1.0e3 * a.bytes_per_site))
    return replace(a, pitch=pitch, read_speed=read)


def budget(d):
    power, area = program(d)
    avg = power.mean() / reference() * OPC[d.layer] * d.width * d.speed / d.pitch
    return dict(
        mean_mw_estimate=avg,
        peak_ratio=d.top,
        nominal_peak_area_nm2=area,
        blank_electrons=electrons(d),
        rate=d.rate,
        gb=d.gb,
    )


def evaluate(d, seeds=(112321,), side=True, correct=True, rx=None):
    if d.pitch - d.width * d.speed < 22:
        raise ValueError("insufficient interval")
    if d.rate < 10:
        raise ValueError("insufficient rate")
    fields = budget(d)
    with protection(d.check):
        if rx is None:
            rx = train(d, side)
        cases = [dict(seed=i, **test(d, rx, capture(d, i), correct)) for i in seeds]
    return dict(
        design=asdict(d),
        **fields,
        ber=sum(t["errors"] for t in cases) / (N * len(cases) * d.bits),
        success=sum(t["ok"] for t in cases),
        trials=cases,
    )


def candidates(gb):
    for k, v, (w, top) in product(
        [2, 3, 4],
        [7.69, 11.535, 15.38],
        [
            (4.0, 1.35),
            (5.0, 1.3),
            (6.0, 1.25),
            (7.5, 1.25),
            (9.0, 1.18),
            (11.0, 1.15),
            (13.0, 1.10),
        ],
    ):
        yield plan(gb, k, v, w, top)


def challenge():
    # Independent attempts at high densities even if the main sweep stops.
    for gb in [250, 350, 500]:
        for k, v in product([2, 3, 4, 5, 6], [7.69, 15.38]):
            for w, top in [(4.0, 1.35), (6.0, 1.25), (9.0, 1.18)]:
                yield plan(gb, k, v, w, top)


def screen():
    rec = []
    misses = 0
    for target in [150, 170, 190, 210, 230, 250, "challenge"]:
        if misses >= 2 and target != "challenge":
            continue
        chosen = []
        for d in challenge() if target == "challenge" else candidates(target):
            try:
                chosen.append(evaluate(d))
            except ValueError as e:
                if str(e) not in (
                    "insufficient rate",
                    "insufficient interval",
                    "two pulse envelopes overlap",
                    "no appreciable mark at this normalised power",
                ):
                    raise
        rec.extend(chosen)
        misses = misses + 1 if not any(r["success"] for r in chosen) else 0
        (OUT / "initial.json").write_text(json.dumps(rec, indent=1) + "\n")
        for gb in sorted(set(round(r["gb"]) for r in chosen)):
            q = [r for r in chosen if round(r["gb"]) == gb]
            b = min(q, key=lambda r: r["ber"])
            print(
                gb,
                len(q),
                sum(r["success"] for r in q),
                round(100 * b["ber"], 4),
                [
                    b["design"][key]
                    for key in ["bits", "pitch", "speed", "width", "top"]
                ],
                flush=True,
            )


if __name__ == "__main__":
    screen()

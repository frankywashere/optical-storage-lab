"""Prespecified repeat and challenge cases for the moving-spot simulation."""

from dataclasses import replace, asdict
from pathlib import Path
import json
import numpy as np
from pulse_channel import (
    Book,
    Noise,
    Physics,
    Run,
    Reader,
    profile,
    calibrate,
    mesh,
    maps,
    PULSES,
)
from pulse_memory import Thermal, pair_maps, events

FROM = Path(__file__).parent
OUT = FROM / "pulse_results"
OUT.mkdir(exist_ok=True)
W = (72, 105, 131, 153, 172, 190, 206, 221)
FOUR = (-50, -17, 17, 50)
FAST = Book(W, FOUR, ticks=6)
DOUBLE = Book((80, 148), FOUR, ("short", "pair"), ticks=6)
SPEED = Book(W, (-22, 22))
SINGLE = Book(W, (-20, 20), ticks=4, cap=25)
ANGLE = 0.31 * np.pi


def compare(
    label,
    b,
    n=5,
    first=47501,
    noise=Noise(),
    run=Run(),
    phys=Physics(),
    cal=Physics(),
    phase=ANGLE,
    r=0.6,
    res=32,
    stack=True,
    sector="split",
    memory=True,
    mismatch=False,
):
    cls = Thermal if memory else Reader
    reader = cls(b, phys=phys, cal=cal, res=res, run=run, phase=phase, r=r)
    recv = Reader(b, run=run) if mismatch else reader
    trials = [
        reader.trial(seed, noise, stack, receiver=recv, sector=sector)
        for seed in range(first, first + n)
    ]
    x, y, da = mesh(b, res)
    mask = maps(b, phys, cal, res)[0]
    area = mask.sum(axis=(1, 2)) * da
    diagnostics = dict(
        area_nm2=area.tolist(),
        centres_nm=((mask * x).sum(axis=(1, 2)) * da / area).tolist(),
        edge_max=float(np.max(mask[:, [0, -1], :])),
        ends_max=float(np.max(mask[:, :, [0, -1]])),
    )
    if memory:
        residual = pair_maps(b, phys, cal, res)
        frac = np.abs(residual).sum(axis=-1) * da / area[None, :]
        diagnostics.update(
            max_pair_integrated_absolute_fraction=float(frac.max()),
            mean_pair_integrated_absolute_fraction=float(frac.mean()),
            max_pair_local_change=float(np.abs(residual).max()),
        )
    row = dict(
        label=label,
        book=asdict(b),
        **b.projection(),
        trials=trials,
        complete=sum(t["all_files"] for t in trials),
        errors=np.sum([t["errors_by_dimension"] for t in trials], axis=0).tolist(),
        noise=asdict(noise),
        run=asdict(run),
        phys=asdict(phys),
        cal=asdict(cal),
        phase_rad=phase,
        amplitude=r,
        res=res,
        stack=stack,
        sector=sector,
        memory=memory,
        mismatch=mismatch,
        events=events(b, cal),
        **diagnostics,
    )
    print(
        label,
        row["complete"],
        n,
        row["errors"],
        round(row["net_GB"], 2),
        round(diagnostics.get("max_pair_integrated_absolute_fraction", 0), 4),
        flush=True,
    )
    return row


def widths():
    phys = Physics()
    e = calibrate("short", 140, phys)[0]
    result = dict(equal_energy=[profile(name, e, phys) for name in PULSES], matched=[])
    for p in [
        phys,
        replace(phys, cooling=1.8),
        replace(phys, cooling=3.5),
        replace(phys, power=2),
        replace(phys, dt=0.05),
        replace(phys, diffusion=600.0),
        replace(phys, reaction=0.15),
    ]:
        result["matched"].append(
            dict(
                physics=asdict(p),
                marks=[profile(name, calibrate(name, 140, p)[0], p) for name in PULSES],
            )
        )
    return result


def suite():
    yield compare("five_bits_6T", FAST, n=12)
    yield compare("four_bits_5T", SPEED, n=8)
    yield compare("four_bits_4T_regular", SINGLE, n=8)
    yield compare("pair_6T", DOUBLE, n=8)
    yield compare("short_alone", replace(DOUBLE, shapes=("short",)))
    yield compare("long_6T", replace(DOUBLE, shapes=("short", "long")))
    yield compare("pair_5T", replace(DOUBLE, ticks=5, shifts=(-36, -12, 12, 36)))
    yield compare("four_widths_pair_6T", replace(DOUBLE, widths=(72, 108, 144, 180)))
    yield compare("five_bits_5T", replace(FAST, ticks=5, shifts=(-46, -15, 15, 46)))
    yield compare(
        "six_bits_6T",
        replace(
            FAST,
            widths=(
                55,
                77,
                94,
                108,
                121,
                133,
                144,
                154,
                164,
                173,
                182,
                190,
                198,
                206,
                214,
                222,
            ),
        ),
    )
    yield compare("five_bits_5T_regular", replace(FAST, ticks=5, cap=25))
    yield compare("five_bits_6T_triple", replace(FAST, cap=100))
    yield compare("single_scan", FAST, n=10, stack=False, first=48001)
    yield compare("four_quadrants", FAST, sector="quad")
    yield compare("sum", FAST, sector="sum")
    yield compare("dose_2pct", FAST, noise=Noise(0.02, 3.0))
    yield compare("position_6nm", FAST, noise=Noise(0.01, 6.0))
    yield compare("drift_1pct", FAST, noise=Noise(0.01, 3.0, 0.01))
    yield compare("half_light", FAST, run=Run(full_count=25000))
    yield compare("phase_zero", FAST, phase=0.0)
    yield compare("no_write_contrast", FAST, n=2, phase=0.0, r=1.0)
    yield compare(
        "faster_cooling_uncorrected", FAST, phys=Physics(cooling=2.0), mismatch=True
    )
    yield compare(
        "faster_cooling_recalibrated",
        FAST,
        phys=Physics(cooling=2.0),
        cal=Physics(cooling=2.0),
    )
    yield compare(
        "squared_reaction_recalibrated",
        FAST,
        phys=Physics(power=2),
        cal=Physics(power=2),
    )
    yield compare(
        "finer",
        FAST,
        n=3,
        phys=Physics(dt=0.05),
        cal=Physics(dt=0.05),
        res=48,
        run=Run(order=6),
    )
    yield compare("new_data", FAST, n=12, first=49001)


if __name__ == "__main__":
    (OUT / "pulses.json").write_text(json.dumps(widths(), indent=2) + "\n")
    results = []
    for row in suite():
        results.append(row)
        (OUT / "files.json").write_text(json.dumps(results, indent=2) + "\n")

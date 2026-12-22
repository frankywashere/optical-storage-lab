"""Simpler detector, equal-area doublet validation and spacing checks."""

from dataclasses import replace
import json
import math
from pulse_channel import Book, Noise, Physics, SYMS, BYTES, calibrate
from pulse_study import FAST, SINGLE, OUT, DOUBLE, compare

SHAPE = replace(
    DOUBLE,
    widths=(126, 190),
    equal_area=True,
    shifts=(-36, -12, 12, 36),
    shapes=("short", "wide"),
)
GUARD = Book((62, 101, 131, 157), (-36, -12, 12, 36), ticks=6)


def ceiling(b=FAST):
    # Conditional AWGN information bound. The decoder is given the noisy
    # energy and position themselves for the short-pulse channel.
    if b.shapes != ("short",):
        raise ValueError("one pulse type only")
    E = [calibrate("short", w, Physics())[0] for w in b.widths]
    ds = max(b.shifts) - min(b.shifts)
    # Use the intended pulse position as the input. Recentring broadens
    # its range slightly if the recipe changes with energy.
    offsets = [calibrate("short", w, Physics())[1] for w in b.widths]
    span = ds + max(offsets) - min(offsets)

    def bound(s):
        return 0.5 * math.log2(
            (((max(E) - min(E)) / 2) ** 2 + (s * max(E)) ** 2) / (s * min(E)) ** 2
        )

    ix = 0.5 * math.log2(1 + (span / (2 * 3)) ** 2)
    slots = b.projection()["net_GB"] * 1e9 / b.bits * SYMS / BYTES
    return dict(
        energy_min=min(E),
        energy_max=max(E),
        span_nm=span,
        slots=slots,
        required_net_bits=8e12 / slots,
        required_framed_bits=b.projection()["bits_needed_for_one_TB"],
        position_upper_bits=ix,
        energy_upper_bits=bound(0.01),
        upper_user_GB=(ix + bound(0.01)) * slots / 8e9,
        ideal_position_and_energy_GB_before_framing=b.bits * slots / 8e9,
    )


def suite():
    for label, b in [("single_detector_QL", FAST), ("single_detector_SL", SINGLE)]:
        yield compare(label, b, n=20, first=55001, stack=False, sector="sum")
    yield compare(
        "single_detector_double_dose_error",
        FAST,
        n=6,
        first=55001,
        stack=False,
        sector="sum",
        noise=Noise(0.02, 3),
    )
    yield compare("guarded_6T", GUARD, n=8, first=55501)
    yield compare("guarded_6T_sum", GUARD, n=8, first=55501, stack=False, sector="sum")
    yield compare(
        "guarded_7T",
        replace(FAST, ticks=7, shifts=(-34, -11, 11, 34)),
        n=8,
        first=55501,
    )
    yield compare(
        "guarded_5T_SL",
        replace(FAST, cap=25, ticks=5, widths=GUARD.widths, shifts=(-32, -11, 11, 32)),
        n=6,
        first=55501,
    )
    yield compare("shape_holdout", SHAPE, n=12, first=56001)
    yield compare("shape_sum", SHAPE, n=6, first=56001, sector="sum")
    yield compare("shape_no_pair_interaction", SHAPE, n=6, first=56001, memory=False)
    yield compare("shape_vary", SHAPE, n=6, first=56001, noise=Noise(0.02, 3))
    yield compare(
        "shape_finer",
        SHAPE,
        n=3,
        first=56001,
        phys=Physics(dt=0.05),
        cal=Physics(dt=0.05),
        res=48,
    )


if __name__ == "__main__":
    (OUT / "bound.json").write_text(json.dumps(ceiling(), indent=2) + "\n")
    out = []
    for row in suite():
        out.append(row)
        (OUT / "follow.json").write_text(json.dumps(out, indent=2) + "\n")

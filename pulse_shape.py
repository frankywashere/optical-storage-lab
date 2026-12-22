"""Check whether an extra pulse can be recognized with matched total conversion."""

from pulse_study import OUT, DOUBLE, compare
from dataclasses import replace
import json


def tests():
    for shape in ("long", "pair", "wide"):
        for ticks in (6,):
            book = replace(
                DOUBLE, equal_area=True, ticks=ticks, shapes=("short", shape)
            )
            yield compare("matched_" + shape, book, n=6, first=54001)
    yield compare(
        "matched_pair_two_positions",
        replace(DOUBLE, equal_area=True, shifts=(-32, 32)),
        n=6,
        first=54001,
    )
    yield compare(
        "matched_wide_regular",
        replace(DOUBLE, equal_area=True, ticks=5, cap=25, shapes=("short", "wide")),
        n=6,
        first=54001,
    )
    yield compare(
        "matched_wide_strong",
        replace(
            DOUBLE,
            widths=(126, 190),
            equal_area=True,
            shifts=(-36, -12, 12, 36),
            shapes=("short", "wide"),
        ),
        n=6,
        first=54001,
    )


if __name__ == "__main__":
    rows = []
    for row in tests():
        rows.append(row)
        (OUT / "shape.json").write_text(json.dumps(rows, indent=2) + "\n")

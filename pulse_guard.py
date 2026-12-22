"""Restrict short-pulse marks AND spaces to roughly two clock ticks or more."""

import json
from pulse_study import OUT, FAST, compare
from pulse_channel import Book, Noise
from dataclasses import replace

SAFE = Book((120, 137, 153, 168, 182, 195, 208, 220), (-34, -11, 11, 34), ticks=7)


def gaps(b):
    if b.shapes != ("short",):
        raise ValueError("assumes round marks")
    return dict(
        mark_T=min(b.widths) / b.tick,
        gap_T=(b.pitch - max(b.widths) - (max(b.shifts) - min(b.shifts))) / b.tick,
    )


def suite():
    for label, b in [
        ("ql7", SAFE),
        ("ql6", Book((120, 141, 161, 181), (-24, -8, 8, 24), ticks=6)),
        ("sl6", Book((152, 176, 199, 222), (-36, -12, 12, 36), ticks=6, cap=25)),
        ("sl5", Book((152, 172, 191, 208), (-7, 7), ticks=5, cap=25)),
    ]:
        assert min(gaps(b).values()) >= 2
        yield compare(label, b, n=8, first=61101, stack=False, sector="sum")
    yield compare("ql7_split", SAFE, n=8, first=61101)
    yield compare(
        "ql7_double_error",
        SAFE,
        n=5,
        first=61101,
        stack=False,
        sector="sum",
        noise=Noise(0.02, 3.0),
    )
    yield compare(
        "ql6_extra_headroom",
        replace(FAST, widths=(96, 140, 176, 207)),
        n=5,
        first=61101,
        stack=False,
        sector="sum",
        noise=Noise(0.02, 3.0),
    )


if __name__ == "__main__":
    out = []
    for r in suite():
        r["nominal"] = gaps(
            Book(
                **{
                    k: tuple(v) if isinstance(v, list) else v
                    for k, v in r["book"].items()
                }
            )
        )
        out.append(r)
        (OUT / "guard.json").write_text(json.dumps(out, indent=2) + "\n")

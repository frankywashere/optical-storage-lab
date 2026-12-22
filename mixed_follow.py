"""Independent file seeds after testing the channel-rotation idea."""

from dataclasses import replace
import json
from combo_study import FIVE, CHECK, SEVEN, NOISY
from mixed_marks import Format, Run, OUT, Optics


def run():
    OUT.mkdir(exist_ok=True)
    data = []

    def check(tag, cap, fmt, settings, n=10, stack=True):
        system = Optics(cap, fmt, settings)
        block = [
            dict(case=tag, **system.check(s, stack=stack)[0])
            for s in range(74930, 74930 + n)
        ]
        data.extend(block)
        print(
            tag,
            cap,
            settings.rotate,
            round(block[0]["net_gb"], 3),
            sum(r["exact"] for r in block),
            n,
            flush=True,
        )
        (OUT / "follow.json").write_text(
            json.dumps(data, indent=1, allow_nan=False) + "\n"
        )

    for rot in (True, False):
        s = replace(NOISY, rotate=rot)
        check("timing_check", 128, CHECK, s)
        check("five", 128, FIVE, s)
        check("seven", 128, SEVEN, s)
    for mode in ("width2", "width4"):
        f = Format(
            long=2.6, timing=0.2, narrow=80, wide=206, lateral=0, low=0.50, mode=mode
        )
        check(mode, 25, f, Run(rotate=True))
        check(mode + "_stress", 25, f, Run(rotate=True, placement=3.0, size=3.0))
    check(
        "timing_check_refined",
        128,
        CHECK,
        replace(NOISY, rotate=True, order=7, reach=3),
        n=5,
    )
    check(
        "timing_check_dim", 128, CHECK, replace(NOISY, rotate=True, full_count=18000.0)
    )
    check(
        "timing_check_single_scan", 128, CHECK, replace(NOISY, rotate=True), stack=False
    )
    check("timing_check_tl", 100, CHECK, replace(NOISY, rotate=True))
    check("timing_check_sl", 25, CHECK, replace(NOISY, rotate=True))


if __name__ == "__main__":
    run()

"""Same-payload comparison at full frame size. Keep detector and code separate."""

import argparse
from pathlib import Path
from optical_trials import Recorded, Layout, Read, Settings
from next_lab import save, trial, payload, SEEDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("scratch/next"))
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    seed = SEEDS[0]
    data = payload(seed)
    persist = save(out, "ring_check")
    for deg in [17, 34, 51]:
        for case, r in [
            ("nominal", Read()),
            ("threshold", Read(threshold_rms=0.015)),
            ("dim", Read(watts=0.0011, blank=0.018, efficiency=0.15)),
        ]:
            if case == "nominal" and deg != 17:
                continue
            d = Recorded(data, Layout("extra32", False, deg), seed, r)
            for use in [False, True]:
                trial(out, rows, data, d, case, Settings(rings=use))
            persist(rows)
    d = Recorded(data, Layout("extra32", False, 51), seed, Read(order=6, reach=3))
    trial(
        out, rows, data, d, "finer pupil and longer optical reach", Settings(rings=True)
    )
    persist(rows)


if __name__ == "__main__":
    main()

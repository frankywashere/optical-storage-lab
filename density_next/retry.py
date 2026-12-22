"""On an uncorrectable packet, try different cross-track estimates on the same saved signal.
Checks only internal decoding and CRC. No input data or imposed offset is available here.
"""

import numpy as np
from packtest import f, test, jobs, launch
import sideways
import sys


def rescue(rx, sig, model, size):
    scans = []
    for k in [0, -6, 6, -12, 12, -18, 18, -24, 24, -30, 30]:
        ll = rx.margins(sideways.undo(sig, k), model)
        scans.append((np.logaddexp(0, -np.abs(ll)).mean(), k, ll))
    scans.sort(key=lambda r: r[0])
    _, first, initial = scans[0]
    blocks = [(f.decode(a, 3, size), a) for a in initial]
    if all(data is not None for data, a in blocks):
        return first, blocks
    # For missing packets, use remaining frame hypotheses in confidence order.
    for _, k, ll in scans[1:]:
        for i, (data, a) in enumerate(blocks):
            if data is None:
                candidate = f.decode(ll[i], 3, size)
                if candidate is not None:
                    blocks[i] = (candidate, ll[i])
        if all(data is not None for data, a in blocks):
            break
    return first, blocks


def worker(job):
    old = sideways.search
    sideways.search = rescue
    try:
        result = test(job)
    finally:
        sideways.search = old
    result[1]["mode"] = "retry"
    return result


if __name__ == "__main__":
    launch("retry", worker, [j for j in jobs("shift") if j[2] != 190], int(sys.argv[1]))

"""Interleave consecutive packets at the physical symbol level to share timing errors."""

import sys
from packtest import f, launch
import protect
from probe import calibrate as plain_calibrate

Base = f.Frame


class Weave(Base):
    @property
    def slices(self):
        if self.span != 3 or self.height != 1:
            raise ValueError("This experiment uses a 12-row, nine-packet strip")
        out = []
        for j, (y, sl) in enumerate(super().slices):
            start = sl.start - (j % 3) * 170
            out.append((y, slice(start + j % 3, start + 510, 3)))
        return out


def calibration(plan, frame, *args):
    # The power staircase uses identical evenly spaced physical marks in both layouts.
    return plain_calibrate(plan, Base(frame.span), *args)


def woven(job):
    f.Frame = Weave
    protect.calibrate = calibration
    try:
        return protect.group(job)
    finally:
        f.Frame = Base
        protect.calibrate = plain_calibrate


if __name__ == "__main__":
    launch(
        "woven",
        woven,
        [x for x in protect.tasks("blocks") if x[1] == "buffered"],
        int(sys.argv[1]),
    )

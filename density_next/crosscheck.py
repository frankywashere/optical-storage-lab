"""Repeat independent timing, radial, and coating tests using interleaved packet positions."""

import sys
import packtest
import probe
from weave import Weave, calibration
from retry import worker as retry


def cross(job):
    initial = packtest.trial.Frame
    old = probe.calibrate
    try:
        packtest.trial.Frame = Weave
        probe.calibrate = calibration
        return retry(job) if job[-1] else packtest.test(job)
    finally:
        packtest.trial.Frame = initial
        probe.calibrate = old


def cases(name):
    for j in packtest.jobs(name):
        if j[1] == "buffered":
            yield j


if __name__ == "__main__":
    for name in sys.argv[2:]:
        packtest.launch("mix_" + name, cross, cases(name), int(sys.argv[1]))

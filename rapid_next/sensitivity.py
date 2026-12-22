"""Ablations on common errors and incremental dose using identical payload and jitter seeds."""

from overlay import trial, f, save, sys, get_context
from accelerate import render


def check(job):
    f.stamp = render
    return trial(job)


if __name__ == "__main__":
    jobs = [
        (L, 6, rho, acc, 1, 32, 0.7, 1.18)
        for rho, acc in [(0, 1), (0.1, 1), (0.5, 1), (1, 1), (0, 0.5), (0, 0.1)]
        for L in (0, 2)
    ]
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        save(pool.map(check, jobs, chunksize=1), "sensitivity")

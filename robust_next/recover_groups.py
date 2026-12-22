"""Replay the low-confidence recovery only where three hard erasures did not suffice."""

from clues import OUT, sys, specs, reload_packet, check
from groups import get_context


def collect(tag):
    for L, w in enumerate(specs[tag][1]):
        if reload_packet(OUT / tag, L, w).count(None) > 3:
            yield tag, L


if __name__ == "__main__":
    args = [a for tag in sys.argv[2:] for a in collect(tag)]
    if args:
        print("Groups needing soft repair", args, flush=True)
        with get_context("spawn").Pool(int(sys.argv[1])) as pool:
            pool.starmap(check, args)

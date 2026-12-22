"""One shade fit, then soft repair. Run each of the eight layer jobs independently."""

from groups import job, get_context, sys
from clues import check


def run(pair):
    from records import reload_packet
    from groups import specs, OUT

    job(pair)
    tag, L = pair
    if reload_packet(OUT / tag, L, specs[tag][1][L]).count(None) > 3:
        check(tag, L)


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        pool.map(
            run,
            [(tag, L) for tag in ("original", "edge") for L in range(4)],
            chunksize=1,
        )

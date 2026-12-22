"""Check whether spending more of each 255-byte block on protection buys reliable density."""

from contextlib import contextmanager
import sys
import json
import packet
from shape_verify import experiment, OUT, pc


@contextmanager
def protection(nchecks):
    # Only used within this single-threaded runner. Keep 255 bytes on the wire
    # so that optics, timing and block boundaries are unchanged.
    assert 32 <= nchecks <= 64 and nchecks % 2 == 0
    previous = (
        packet.R,
        packet.K,
        pc.BYTES,
        packet._MUL,
        packet._INV,
        packet._GEN,
        packet._CHECK,
    )
    try:
        packet.R = nchecks
        packet.K = packet.N - nchecks
        pc.BYTES = packet.K - packet.HEADER.size
        packet._MUL, packet._INV, packet._GEN, packet._CHECK = packet._tables()
        yield
    finally:
        (
            packet.R,
            packet.K,
            pc.BYTES,
            packet._MUL,
            packet._INV,
            packet._GEN,
            packet._CHECK,
        ) = previous


def run(name):
    a = (6, 6, 1, 2.1)
    b = (7, 6, 2, "single")
    c = (6, 5, 2, "single")
    configs = {
        "dense": [(a, 40), (a, 48), (a, 56)],
        "guard": [(b, 40), (b, 48), (c, 40)],
    }
    result = []
    for spec, k in configs[name]:
        with protection(k):
            print("Parity bytes", k, flush=True)
            m = experiment(spec, n=24, seed=610523)
            m.update(parity=k, payload=pc.BYTES)
            result.append(m)
            (OUT / f"parity_{name}.json").write_text(
                json.dumps(result, indent=1) + "\n"
            )


if __name__ == "__main__":
    run(sys.argv[1])

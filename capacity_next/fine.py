"""Retry after inspecting nearby offsets. All attempts use the same saved light."""

from recenter import relocate
from header import Header


def nearby(dec, j, sig, packets):
    # The nearest sampled offset from the previous attempt is available on a miss.
    out = packets[:]
    shift = dec.estimates[-1]
    steps = 0
    for dx in (1, -1, 2, -2, 4, -4):
        if None not in out:
            break
        dec.strip = j
        b = Header.read(dec, relocate(sig, shift + dx))[2]
        steps += 1
        for i, u in enumerate(b):
            if (
                u is not None
                and int.from_bytes(u[:4], "big") == dec.layer * 1000000 + j * 9 + i
                and len(u) == dec.size
            ):
                assert out[i] is None or out[i] == u[4:]
                out[i] = u[4:]
    return out, steps

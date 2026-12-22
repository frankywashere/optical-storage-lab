"""Replay from optical traces alone, including the soft fallback whenever needed."""

from groups import decode, Path, sys, get_context, specs
from clues import solve


def layer(args):
    tag, L, folder = args
    # Deliberately avoid any access to source bytes or stored packet decisions.
    result, packets, _ = decode(tag, L, folder)
    w = specs[tag][1][L]
    if result is None:
        # The clue solver normally accepts saved decisions. This replay
        # gives it only decisions freshly obtained from this optical input.
        result, _, _ = solve(tag, L, folder, received=packets)
    if result is None:
        raise ValueError(f"Failed group {tag} layer {L}")
    assert len(result) == 177 and all(len(x) == w for x in result)
    return b"".join(result)


if __name__ == "__main__":
    tag = sys.argv[1]
    folder = Path(sys.argv[2])
    assert sorted(f.name for f in folder.iterdir()) == [
        f"optical{L}.npz" for L in range(4)
    ]
    with get_context("spawn").Pool(int(sys.argv[4])) as pool:
        decoded = pool.map(layer, [(tag, L, folder) for L in range(4)])
    Path(sys.argv[3]).write_bytes(b"".join(decoded))
    print(tag, "optical replay", sum(map(len, decoded)))

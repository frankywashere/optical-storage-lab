"""Replay a four-layer experiment from nested read averages, without reference files."""

from rapid_protocol import CONFIGS, play, config, Path, sys, get_context, W


def layer(job):
    tag, L, folder, fft = job
    src, slow, policy = CONFIGS[tag]
    config(tag, src, slow)
    group, decisions, log, hist = play(tag, L, policy, folder, fft=fft)
    assert group is not None and len(group) == 177
    assert all(len(p) == W[L] for p in group)
    print(
        "layer",
        L,
        "total pass-strips",
        sum(r["extra"] for r in log),
        "loss history",
        hist,
        flush=True,
    )
    return b"".join(group)


if __name__ == "__main__":
    tag, folder, dest, n = sys.argv[1:5]
    assert sys.argv[5:] in ([], ["--fft"])
    fft = bool(sys.argv[5:])
    folder = Path(folder)
    assert sorted(x.name for x in folder.iterdir()) == [
        f"passes{L}.npz" for L in range(4)
    ]
    with get_context("spawn").Pool(int(n)) as pool:
        result = b"".join(pool.map(layer, [(tag, L, folder, fft) for L in range(4)]))
    Path(dest).write_bytes(result)
    print(tag, "decoded bytes", len(result))

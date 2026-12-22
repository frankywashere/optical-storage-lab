"""Replay using registered optical observations and public pilots alone. Compare outside."""

from area_rx import np, sys, play, schedule, get_context, outcome, time, write_csv
from revise import repair, savepack
from pathlib import Path


def layer(args):
    L, tag, folder, target, compiled = args
    schedule_here = schedule("full", int(tag[-1]), tag, L)
    first = schedule_here[0][0]
    labels = np.load(folder / f"label{L}.npy")

    def read(i, n):
        return np.load(folder / f"v{L}_{i}_{n}.npy")

    def hints(got, seen, n, stamp):
        if n != first:
            return
        t = time.perf_counter()
        savepack(target / f"initial{L}.bin", got, L)
        hist = repair("full", L, got, folder, seen, compiled=compiled)
        savepack(target / f"assisted{L}.bin", got, L)
        write_csv(target / f"gain{L}.csv", hist)
        print("extra processing", L, time.perf_counter() - t, flush=True)

    got, ledger, times = play(
        "full",
        L,
        schedule_here,
        read,
        labels,
        lambda i: None,
        limit=3,
        correct_rows=tag == "range5",
        callback=hints,
    )
    write_csv(target / f"trials{L}.csv", ledger)
    write_csv(target / f"times{L}.csv", times)
    savepack(target / f"packets{L}.bin", got, L)
    result = outcome("full", L, got)
    assert None not in result
    data = b"".join(b"".join(group) for group in result)
    print("replayed", tag, L, len(data), flush=True)
    return data


if __name__ == "__main__":
    tag, folder, target, workers, *flags = sys.argv[1:]
    assert flags in ([], ["--fast"])
    start = time.perf_counter()
    assert tag in ("range4", "range5")
    folder = Path(folder)
    target = Path(target)
    assert all(
        p.suffix == ".npy" and p.name.startswith(("label", "v"))
        for p in folder.iterdir()
    )
    target.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(int(workers)) as pool:
        product = b"".join(
            pool.map(layer, [(L, tag, folder, target, bool(flags)) for L in range(4)])
        )
    assert len(product) == 8729640
    (target / "recovered.bin").write_bytes(product)
    print(
        "decoded", len(product), "in seconds", time.perf_counter() - start, flush=True
    )

"""Compare the vectorized power controller to a direct six-neighbour calculation."""

from shades import f, scan, np, Neighbours


def check():
    scan.select(14)
    frame = scan.Weave(3)
    levels = np.r_[0, np.arange(7) + 1.0]
    bank = np.stack((levels, levels * 1.1))
    rows, cols = frame.shape
    keep = frame.keep
    x, _ = f.fill(frame, None, np.random.default_rng(881))
    idx = (np.arange(rows)[:, None] % 2, x)
    plain = bank[idx]
    tilt = Neighbours(bank, keep, -0.035)[idx]
    opposite = Neighbours(bank, keep, +0.035)[idx]
    assert np.allclose((tilt + opposite) * 0.5, plain)
    assert np.array_equal(tilt[~keep], plain[~keep])
    assert not tilt[x == 0].any()
    assert np.all(tilt >= plain * 0.965 - 1e-12)
    assert np.all(tilt <= plain * 1.035 + 1e-12)
    for i, j in zip(*np.where(keep)):
        s = 1 if i % 2 else -1
        coords = [
            (i, j - 1),
            (i, j + 1),
            (i - 1, j),
            (i + 1, j),
            (i - 1, j + s),
            (i + 1, j + s),
        ]
        mean = (
            sum(
                x[a, b] / 3.5 - 1
                for a, b in coords
                if 0 <= a < rows and 0 <= b < cols and keep[a, b]
            )
            / 6
        )
        assert abs(tilt[i, j] - plain[i, j] * (1 - 0.035 * mean)) < 1e-12
    print(
        "Power controls checked across",
        keep.sum(),
        "positions, including blank cells and strip boundaries.",
    )


if __name__ == "__main__":
    check()

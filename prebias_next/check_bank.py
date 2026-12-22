"""Independent six-neighbour and pairing checks, including the cropped outer rows."""

from controller import np, Bank, band, SCR, HERE, WIDTHS


def verify():
    band.scan.select(14)
    frame = band.scan.Weave(3)
    keep = np.tile(frame.keep[:1], (24, 1))
    rng = np.random.default_rng(7710)
    x = np.vstack([band.f.fill(frame, None, rng)[0] for i in range(2)])
    height, width = x.shape
    y = np.arange(height)[:, None] % 2
    raw = np.stack([np.linspace(0, p, 8) for p in (1.0, 1.1)])
    target = np.zeros_like(x, dtype=float)
    for a, b in zip(*np.where(keep)):
        q = 1 if a % 2 else -1
        sites = [
            (a, b - 1),
            (a, b + 1),
            (a + 1, b),
            (a - 1, b),
            (a + 1, b + q),
            (a - 1, b + q),
        ]
        target[a, b] = (
            sum(
                (x[k, l] / 3.5 - 1)
                for k, l in sites
                if 0 <= k < height and 0 <= l < width and keep[k, l]
            )
            / 6
        )
    for gain in (0.0, 0.09, 0.16, 0.035, -0.025):
        cmd = Bank(raw, keep[:1], gain, "gain")[y, x]
        assert np.allclose(cmd, raw[y, x] * (1 - gain * target), atol=1e-14, rtol=0)
        assert not cmd[x == 0].any()
        assert np.array_equal(cmd[~keep], raw[y, x][~keep])
    print(
        "All 36,720 intended positions per setting match scalar neighbour calculations."
    )


def pairing():
    for L, w in enumerate(WIDTHS):
        base = HERE.parent / "robust_next" / "scratch" / f"stress{L}"
        payload = base.with_suffix(".bin").read_bytes()
        with np.load(base.with_suffix(".npz")) as fp:
            pilots = fp["pilots"]
            raw = fp["signals"]
        assert len(payload) == 36 * (w + 4)
        for tag in ("nine", "sixteen", "faint", "small", "reverse"):
            file = SCR / f"{tag}_{L}"
            assert file.with_suffix(".bin").read_bytes() == payload
            with np.load(file.with_suffix(".npz")) as fp:
                assert np.array_equal(fp["pilots"], pilots)
                assert fp["signals"].shape == raw.shape == (9, 2, 24, 6384)
                assert not np.array_equal(fp["signals"], raw)
    print(
        "All 20 candidate recordings have identical original bytes and pilot labels to their controls, with different optical observations."
    )


if __name__ == "__main__":
    import sys

    verify()
    if sys.argv[1:] == ["pair"]:
        pairing()

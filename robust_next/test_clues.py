"""Check the bit equations against independent byte products and sanity cases."""

from clues import propose, np, slow_outer
from spatial import fit, f, scan
from band import centre
from wavefit import retime
from scenes import OUT
from optical import Both


def test():
    rng = np.random.default_rng(475)
    width = 42
    originals = [rng.bytes(width) for _ in range(177)]
    full = slow_outer.encode(originals, 3, total=180, width=width)
    by = np.frombuffer(b"".join(full), dtype="u1").reshape(180, width)
    truth = 1.0 - 2.0 * np.unpackbits(by, axis=1)
    for missing in (
        [1, 2, 3, 4],
        [0, 10, 11, 12, 70, 79, 127, 145, 179],
        [20, 32, 44, 55, 66, 77, 88, 99, 177, 178, 179],
    ):
        pieces = full.copy()
        for i in missing:
            pieces[i] = None
        assert slow_outer.decode(pieces, 3, total=180, width=width) is None
        s = 10.0 * truth.copy()
        for j in range(width):
            i = missing[j % len(missing)]
            s[i, j * 8 + j % 8] *= -0.01
        hints = propose(pieces, s)
        assert np.array_equal(hints[missing], truth[missing])
        assert not hints[[i for i in range(180) if i not in missing]].any()
        # No information about missing bits. Many solutions satisfy the equations.
        blank = propose(pieces, np.zeros_like(s))
        assert not np.array_equal(blank[missing], truth[missing])
    print("Three test groups passed, including missing parity and no confidence.")


def check_origin():
    # The fast reader must reproduce the older filter when its support is the same.
    with np.load(OUT / "higher" / "optical0.npz") as z:
        pilots = [retime(u, 148) for u in z["signals"][:5]]
        known = z["pilots"]
    scan.select(14)
    f.features = centre
    base = Both(pilots, known, 668)
    modern = fit(0, 664, pilots, known, (5, 22, 16), 1.0e-5)
    for x in [pilots[1], pilots[-1]]:
        actual = modern.initial(x)[0]
        expected = base.initial(x)[0]
        assert np.allclose(actual, expected, atol=1.0e-6, rtol=1.0e-7), np.max(
            abs(actual - expected)
        )
    print("Matched both 11-row filter implementations.")


if __name__ == "__main__":
    test()
    check_origin()

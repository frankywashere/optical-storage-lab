"""Exercise one optical write/read pair and validate every accepted packet."""

from test_speed import ROOT, np, fit, g, P, refine, expected, position, inspect_strip

if __name__ == "__main__":
    loc = ROOT / "region_next" / "recording"

    def read(k):
        return np.load(loc / f"v0_{k}_10.npy")

    params = refine(
        fit(0, [read(i) for i in range(-5, 0)], np.load(loc / "label0.npy"))
    )
    v = g.retime(read(0), P)
    data, _, _ = inspect_strip(*params, 0, v, [None] * 9, 18)
    truth = expected(0, 18)[1]
    assert any(data)
    for i, packet in enumerate(data):
        a, b = position(0, i, 18)
        assert packet is None or packet == i.to_bytes(4, "big") + truth[a][b]
    print("Correct packets on one strip", 9 - data.count(None), "of 9")

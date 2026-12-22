"""Remove all scan noise and clock jitter as a separate diagnostic of the write bottleneck."""

from area_rx import OUT, folder, np, fit, inspect_strip, g, P, save_result, score, sys
from rowfix import refine


def try_layer(n, L):
    base = folder("test", n, L)
    save = OUT / f"ideal{n}"
    save.mkdir(exist_ok=True)

    def read(i):
        return np.load(base / f"view{i}.npy").astype("f4")

    labels = np.stack([np.load(base / f"known{i}.npy") for i in range(-5, 0)])

    def align(obs):
        obs = obs.copy()
        obs[:, 1::2] = np.roll(obs[:, 1::2], -2, axis=-1)
        return obs

    params = refine(fit(L, [align(read(i)) for i in range(-5, 0)], labels))
    got = []
    trials = []
    for j in range(20):
        if j % 2 == 0:
            sig = g.retime(align(read(j // 2)), P)
        v = sig if not j % 2 else np.roll(sig, 12, axis=1)
        b, h, it = inspect_strip(*params, j, v, [None] * 9, 30)
        got.append(b)
        trials.append(
            dict(
                layer=L,
                j=j,
                iterations=it,
                shift=h,
                correct=9 - b.count(None),
                gaps="".join(str(i) for i, x in enumerate(b) if x is None) or "-",
            )
        )
    missing = sum(b.count(None) for b in got)
    print("noiseless", n, L, missing, flush=True)
    save_result("test", L, got, save, trials, [dict(layer=L, missing=missing)])
    score("test", n, L, got, save)


if __name__ == "__main__":
    for N in map(int, sys.argv[1:]):
        for L in (2, 0, 1, 3):
            try_layer(N, L)

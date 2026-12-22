"""Blind full replay of layer zero from the existing recordings, with CPU outer repair."""

import metal_api as m
import packets as pack
from metal_api import np, time, AREA, HERE, fs, g, P
from revise import repair, savepack, outcome


def replay():
    m.L = pack.L = 0
    chip = m.prepare()
    print(chip)
    capture = AREA / "recording"

    def read(i):
        return np.load(capture / f"v0_{i}_10.npy")

    start = time.perf_counter()
    d, model, predict = m.refine(
        m.fit(0, [read(i) for i in range(-5, 0)], np.load(capture / "label0.npy"))
    )
    assert d.size == m.dim and d.layer == 0
    fit_s = time.perf_counter() - start
    got = []
    rows = []
    for base in range(0, 360, 32):
        st = time.perf_counter()
        obs = []
        for j in range(base, min(base + 32, 360)):
            if j % 2 == 0:
                v = g.retime(read(j // 2), P)
            _, err, raw = fs.observe(
                d, model, v if not j % 2 else np.roll(v, 12, axis=1)
            )
            obs.append((j, None, err, raw))
        t = time.perf_counter()
        out, steps, dev, check = pack.tile(d, predict, obs)
        row = dict(
            start=base,
            count=len(obs),
            optical_s=t - st,
            decode_s=time.perf_counter() - t,
            kernel_s=dev,
            checks_s=check,
            accepted=sum(9 - a.count(None) for a in out),
        )
        print(row, flush=True)
        rows.append(row)
        got.extend(out)
    savepack(HERE / "initial.bin", got, 0)
    split = time.perf_counter()
    hist = repair("full", 0, got, capture, [10] * 180, compiled=True)
    savepack(HERE / "assisted.bin", got, 0)
    orig = outcome("full", 0, got)
    assert None not in orig
    data = b"".join(b"".join(group) for group in orig)
    timing = dict(
        fit_s=fit_s,
        initial_s=split - start,
        repair_s=time.perf_counter() - split,
        decoded=len(data),
    )
    print(timing, flush=True)
    (HERE / "recovered.bin").write_bytes(data)
    m.write_csv("layer.csv", rows)
    m.write_csv("repair.csv", hist)
    m.write_csv("total.csv", [timing])


if __name__ == "__main__":
    replay()

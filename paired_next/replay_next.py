"""Decode four randomly ordered simulated layers using public calibration and raw scans."""

import sys
from pathlib import Path
import numpy as np
from framed import OUT, Frame, Receiver, align, encoded
from sideways import search


def make():
    from trial import evaluate

    layers = []
    for mid, offset in [(64, -21.0), (11, 13.0), (150, -17.0), (255, 23.0)]:
        result = evaluate(
            mid,
            "stress",
            "soft",
            1,
            810000 + mid,
            radial=offset,
            controls=False,
            save=layers,
        )
        assert result[0]["layer"] == len(layers) - 1
        print(mid, "uncompensated before quantization", result[0]["exact"], "/3")
    # No model IDs, payload bits, controller settings, offsets or seeds go to the reader.
    order = [2, 0, 3, 1]
    raw = np.stack([layers[i][0] for i in order])
    pilots = np.stack([layers[i][1] for i in order])
    adc = np.rint(np.clip(raw / 1.05, 0, 1) * 255).astype("u1")
    np.savez_compressed(OUT / "traces.npz", detector=adc, public=pilots)
    (OUT / "original.bin").write_bytes(b"".join(a[2] for a in layers))


def layer(raw, pilots):
    frame = Frame()
    rx = Receiver(frame)
    if raw.shape != (6, 16, 12, 2400) or pilots.shape != (5, 12, 600):
        raise ValueError("Unexpected scan dimensions")
    signals = []
    for trace in raw:
        z, _, score = align(trace.astype(float) * (1.05 / 255), frame, 210)
        if np.min(score) < 0.6:
            raise ValueError("Missing time reference")
        signals.append(z)
    model = rx.fit(list(zip(signals[:-1], pilots, strict=True)))
    amount, blocks = search(rx, signals[-1], model, 460)
    recovered = []
    for data, ll in blocks:
        if data is None:
            raise ValueError("Failed error correction")
        packet = int.from_bytes(data[:4], "big")
        errors = int(np.count_nonzero(encoded(data, 3)[1] != (ll < 0)))
        recovered.append((packet, data[4:], errors))
    return amount, recovered


def recover(path):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"detector", "public"}:
            raise ValueError("Unexpected capture")
        captures = z["detector"]
        known = z["public"]
    if len(captures) != 4:
        raise ValueError("Expected four layers")
    parts = {}
    for trace, x in zip(captures, known, strict=True):
        amount, out = layer(trace, x)
        for key, payload, count in out:
            if key in parts:
                raise ValueError("Duplicate address")
            parts[key] = payload
        print(
            "First address",
            out[0][0],
            "chosen correction in nm",
            amount,
            "raw errors",
            sum(a[2] for a in out),
        )
    keys = [1000000 * j + i for j in range(4) for i in range(3)]
    if sorted(parts) != keys:
        raise ValueError("Incomplete data")
    return b"".join(parts[k] for k in keys)


def test():
    data = recover(OUT / "traces.npz")
    assert len(data) == 5472 and data == (OUT / "original.bin").read_bytes()
    with np.load(OUT / "traces.npz", allow_pickle=False) as z:
        traces, known = z["detector"][0], z["public"][0]
    traces[-1].fill(240)
    try:
        layer(traces, known)
    except ValueError as exc:
        assert "Missing time reference" in str(exc)
    else:
        raise AssertionError("Erased track accepted")
    print("Replay exact, erased strip rejected. User bytes", len(data))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
        test()
    elif sys.argv[1] == "test":
        test()
    else:
        data = recover(Path(sys.argv[1]))
        with open(sys.argv[2], "xb") as f:
            f.write(data)

"""Reproducible file experiments. All outputs are local, no device access."""

import argparse
from dataclasses import replace
from pathlib import Path
import json
import time
import numpy as np
from medium import FORMATS, T, V, PATH, GB_TICK, stats, medium_for
from optics import Read
from channel import send, evaluate, recover, signals
import packet

TRAINING = 2048
PRIMARY = ("size8", "adaptive16")
CHECKS = (
    "slant",
    "power4",
    "pair4",
    "mix8",
    "time8",
    "time16",
    "dense8",
    "dense16",
    "tight8",
    "size8",
    "early16",
    "adaptive16",
    "crowded16",
    "extra32",
    "small8",
    "bright16",
)
SIZES = (16384, 16384, 16384)
SEEDS = (37219, 57229, 78137)


def trial(
    data,
    name,
    seed,
    scenario="base",
    med=None,
    receiver=None,
    training=TRAINING,
    saved=None,
    quadrants=True,
):
    fmt = FORMATS[name]
    m = med or medium_for(fmt)
    r = receiver or Read()
    start = time.perf_counter()
    y = send(data, fmt, m, r, seed, training)
    write_time = time.perf_counter() - start
    if saved:
        # Data-free replay. The pilot can be generated from the format.
        np.savez_compressed(
            saved / "readback.npz",
            samples=y.astype("float32"),
            name=fmt.name,
            training=training,
        )
        y = load_signals(saved / "readback.npz")[0]
    start = time.perf_counter()
    result, out = evaluate(data, fmt, y, training, quadrants=quadrants)
    decode_time = time.perf_counter() - start
    result.update(
        scenario=scenario,
        seed=seed,
        bytes=len(data),
        training=training,
        sim_seconds=round(write_time, 3),
        decode_and_check_seconds=round(decode_time, 3),
    )
    if saved and out is not None:
        (saved / "recovered.bin").write_bytes(out)
    if saved:
        np.save(
            saved / "power_traces.npy",
            signals(y[:training])[:, :, 0].astype(np.float32),
        )
    print(
        name,
        scenario,
        seed,
        "OK" if result["exact"] else "FAIL",
        result["errors"],
        "errors",
        round(100 * result["ber"], 4),
        "% worst",
        result["worst_word_bytes"],
        "bytes",
        flush=True,
    )
    return result


def load_signals(filename):
    with np.load(filename, allow_pickle=False) as f:
        return f["samples"].astype(float), FORMATS[f["name"].item()], int(f["training"])


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sweep(folder):
    d = np.random.default_rng(80991).bytes(8192)
    rows = [trial(d, n, 69091, "screen") for n in CHECKS]
    rows.append(trial(d, "slant", 69091, "summed detector", quadrants=False))
    rows.append(
        trial(
            d,
            "slant",
            69091,
            "coincident spots",
            med=replace(medium_for(FORMATS["slant"]), separation=0),
        )
    )
    rows.append(trial(d, "adaptive16", 69091, "summed detector", quadrants=False))
    save_json(folder / "screen.json", rows)


def checks(folder):
    rows = []
    for name in PRIMARY:
        fmt = FORMATS[name]
        m = medium_for(fmt)
        r = Read()
        for seed, size in zip(SEEDS, SIZES):
            d = np.random.default_rng(seed + 50001).bytes(size)
            rows.append(trial(d, name, seed, "held out"))
        # Paired checks use the same fresh payload and manual channel seed.
        d = np.random.default_rng(37601).bytes(8192)
        cases = [
            ("control", m, r),
            ("refined", replace(m, slices=10, grid=6), replace(r, order=6, reach=3)),
            ("threshold 0%", m, replace(r, threshold_rms=0.0)),
            ("threshold 1.5%", m, replace(r, threshold_rms=0.015)),
            ("threshold 2%", m, replace(r, threshold_rms=0.02)),
            ("weak return", m, replace(r, watts=0.0011, blank=0.018, efficiency=0.15)),
            ("low contrast", m, replace(r, amplitude=0.75)),
            ("phase shift", m, replace(r, amplitude=0.5 * np.exp(0.4j))),
            ("staggered tracks", m, replace(r, side_phase=0.47)),
            ("timing RMS 6 nm", m, replace(r, timing_rms=6.0)),
            ("heat diffusion 700", replace(m, diffusivity=700), r),
            ("faster cooling", replace(m, cooling=2.0), r),
            ("slower cooling", replace(m, cooling=3.0), r),
        ]
        for label, mat, reader in cases:
            rows.append(trial(d, name, 87071, label, mat, reader))
        save_json(folder / "checks.json", rows)


def replay(path):
    samples, fmt, training = load_signals(path)
    _, data = recover(samples, fmt, training)
    if data is None:
        raise ValueError("Frame rejected by error correction or checksum")
    return data


def demo(folder, filename, name):
    d = (
        filename.read_bytes()
        if filename
        else np.random.default_rng(490013).bytes(32768)
    )
    (folder / "original.bin").write_bytes(d)
    (folder / "recovered.bin").unlink(missing_ok=True)
    r = trial(d, name, 702101, "file", saved=folder)
    save_json(folder / "file.json", r)
    if not r["exact"]:
        raise SystemExit("File failed. Saved observations and error counts.")
    assert replay(folder / "readback.npz") == d
    print("Byte-for-byte replay passed", len(d), "bytes")
    print(
        "Conditional full-annulus extrapolation",
        r["projected_GB"],
        "GB",
        r["projected_MB_s"],
        "MB/s at assumed 4x timing",
    )


def bounds():
    target = 1000 / GB_TICK
    return dict(
        path_km=PATH / 1e12,
        GB_per_bit_per_tick=GB_TICK,
        electrons_per_blank_tick=Read().electrons,
        shot_fraction=Read().electrons ** -0.5,
        target_bits_per_tick=target,
        net_bits_per_five_tick_cell=5 * target,
        required_gross_with_RS=target * 5 * packet.N / packet.K,
        ticks_per_second=V / T * 1e9,
        mark_shapes_bound={
            str(n): GB_TICK * np.log2((1 + np.sqrt(1 + 4 * np.sqrt(n))) / 2)
            for n in [1, 2, 16, 32]
        },
        shapes_needed=((2**target) * (2**target - 1)) ** 2,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=["demo", "sweep", "checks", "all", "replay"],
        nargs="?",
        default="demo",
    )
    p.add_argument("--input", type=Path, help="File for demo, or sensor NPZ for replay")
    p.add_argument("--name", choices=list(FORMATS), default="adaptive16")
    p.add_argument("--out", type=Path, default=Path("scratch"))
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "replay":
        data = replay(args.input or out / "readback.npz")
        (out / "replayed.bin").write_bytes(data)
        print("Frame accepted", len(data), "bytes")
        return
    if args.mode in ("all", "sweep"):
        sweep(out)
    if args.mode in ("all", "checks"):
        checks(out)
    if args.mode in ("all", "demo"):
        demo(out, args.input, args.name)
    save_json(out / "bounds.json", bounds())
    save_json(
        out / "marks.json",
        {n: stats(FORMATS[n], medium_for(FORMATS[n])) for n in PRIMARY + ("slant",)},
    )


if __name__ == "__main__":
    main()

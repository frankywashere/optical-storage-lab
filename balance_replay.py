"""Replay 48 simulated balanced patches. The reference file is for scoring only.

python3 -B balance_replay.py generate
python3 -B balance_replay.py recover balance_results/demo.npz recovered.bin
python3 -B balance_replay.py benchmark
"""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

import balance_codec as codec
from drive_channel import estimate
from drive_write import Design

OUT = Path(__file__).resolve().parent / "balance_results"
PATCHES = 48
FILTERS = ("means", "mean", "w", "avg", "correction", "side")


def generate():
    from balance_study import adjust, calibrate, change, closest, design, expose

    seed = 85_000_000
    m = closest()[2]
    d = replace(adjust(design(180, m["layer"]), 64, False), pitch=160.0, noise=0.01)
    powers, rx = calibrate(d, m, seed)
    files, signals = [], []
    for i in range(PATCHES):
        data = np.random.default_rng([seed, 214, i]).bytes(codec.B)
        files.append(data)
        states = codec.write(data)
        signals.append(expose(d, m, powers, states, seed + 2 + i, change("skew", i)))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / "demo.npz",
        signals=np.stack(signals),
        design=json.dumps(asdict(d)),
        **{key: rx[key] for key in FILTERS},
    )
    (OUT / "demo.bin").write_bytes(b"".join(files))


def load(source):
    with np.load(source, allow_pickle=False) as archive:
        d = Design(**json.loads(str(archive["design"])))
        rx = {key: archive[key] for key in FILTERS}
        signals = archive["signals"]
    if signals.shape != (PATCHES, codec.NY, 4 * codec.NX):
        raise ValueError("Expected 48 complete signal patches")
    return d, rx, signals


def recover(d, rx, signals):
    pieces, methods = [], Counter()
    for i, signal in enumerate(signals):
        data, method = codec.read(estimate(d, rx, signal))
        if data is None or len(data) != codec.B:
            raise ValueError(f"Patch {i} failed integrity or length checks")
        pieces.append(data)
        methods[method] += 1
    return b"".join(pieces), methods


def benchmark(rounds):
    if rounds < 1:
        raise ValueError("Use at least one timing round")
    traces = load(OUT / "demo.npz")
    recovered, methods = recover(*traces)  # Warm up decoder before reading reference.
    original = (OUT / "demo.bin").read_bytes()
    if recovered != original:
        raise ValueError("Replay differs from original")
    files = [original[j : j + codec.B] for j in range(0, len(original), codec.B)]
    for data in files:
        codec.write(data)  # Warm up encoder.
    elapsed = {"encode": [], "decode": []}
    for _ in range(rounds):
        start = perf_counter()
        for data in files:
            codec.write(data)
        elapsed["encode"].append(perf_counter() - start)
        start = perf_counter()
        recovered, _ = recover(*traces)
        elapsed["decode"].append(perf_counter() - start)
        if recovered != original:
            raise ValueError("Timed replay differs from original")
    result = dict(
        patches=PATCHES,
        payload_bytes=len(original),
        exact_match=True,
        methods=methods,
        rounds=rounds,
        scope="Warm CPU wall time for write and estimate + read, excluding simulation and file I/O",
        seconds=elapsed,
        median_MBps={k: len(original) / median(v) / 1e6 for k, v in elapsed.items()},
    )
    report = json.dumps(result, indent=2)
    (OUT / "benchmark.json").write_text(report + "\n")
    print(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("generate")
    replay = commands.add_parser("recover")
    replay.add_argument("source")
    replay.add_argument("output", help="New binary file or - for stdout")
    commands.add_parser("benchmark").add_argument("--rounds", type=int, default=7)
    args = cli.parse_args()
    if args.command == "generate":
        generate()
    elif args.command == "benchmark":
        benchmark(args.rounds)
    else:
        data, _ = recover(*load(args.source))
        if args.output == "-":
            sys.stdout.buffer.write(data)
        else:
            with open(args.output, "xb") as dest:
                dest.write(data)


if __name__ == "__main__":
    main()

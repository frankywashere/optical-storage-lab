"""Run the inner-code extension and its timing/material stress tests."""

from dataclasses import replace
from pathlib import Path
import time
import argparse
import numpy as np
from medium import FORMATS, medium_for, T
from optics import Read
from channel import evaluate, send
from confidence import run_frame, repair, soft_read
import packet
from run import save_json


def replay(path):
    with np.load(path, allow_pickle=False) as source:
        samples = source["samples"].astype(float)
        fmt = FORMATS[source["name"].item()]
        llr = soft_read(samples, fmt, int(source["training"]))
        return packet.decode(repair(llr)[: int(source["outer_bits"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("scratch"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    if args.replay:
        (folder / "soft_replayed.bin").write_bytes(replay(args.replay))
        return
    runs = []

    def test(name, data, seed, case, med=None, read=Read(), record=False):
        path = folder / "soft_readback.npz" if record else None
        start = time.perf_counter()
        info, out = run_frame(
            data, FORMATS[name], seed, read=read, saved=path, medium=med
        )
        info.update(case=case, sim_seconds=round(time.perf_counter() - start, 3))
        if record:
            (folder / "soft_original.bin").write_bytes(data)
            (folder / "soft_recovered.bin").unlink(missing_ok=True)
            if out is not None:
                (folder / "soft_recovered.bin").write_bytes(out)
                assert replay(path) == out
        print(
            case,
            name,
            seed,
            info["errors_before"],
            info["errors_after_inner"],
            info["exact"],
            flush=True,
        )
        runs.append(info)
        save_json(folder / "soft.json", runs)

    for name in ["extra32", "small8"]:
        for seed in [8593, 44251, 21093]:
            payload = np.random.default_rng(90224 + seed).bytes(32768)
            test(
                name,
                payload,
                seed,
                "held out",
                record=(name == "extra32" and seed == 8593),
            )
    payload = np.random.default_rng(42033).bytes(8192)
    for name in ["bright16", "crowded16"]:
        test(name, payload, 8871, "screen")
    for name in ["extra32", "small8", "adaptive16"]:
        m = medium_for(FORMATS[name])
        for case, mat, r in [
            ("control", m, Read()),
            ("threshold 1.5%", m, Read(threshold_rms=0.015)),
            ("threshold 2%", m, Read(threshold_rms=0.02)),
            ("quantized", replace(m, quantize=True), Read()),
            ("write jitter", replace(m, quantize=True, jitter=T / 16), Read()),
            ("staggered tracks", m, Read(side_phase=0.47)),
            ("refined", replace(m, grid=5, slices=8), Read(reach=3, order=5)),
            (
                "combined",
                replace(m, quantize=True, jitter=T / 16),
                Read(
                    threshold_rms=0.015,
                    watts=0.0011,
                    blank=0.018,
                    efficiency=0.15,
                    side_phase=0.47,
                ),
            ),
        ]:
            test(name, payload, 8871, case, mat, r)
    # Independent check on uncoded timing stress, same RS code as run.py.
    base = []
    for name in ["adaptive16", "size8"]:
        fmt = FORMATS[name]
        for shift in [0, T / 16, T / 8]:
            m = replace(medium_for(fmt), quantize=True, jitter=shift)
            y = send(payload, fmt, m, seed=8871)
            row, _ = evaluate(payload, fmt, y)
            base.append(dict(row, write_jitter_nm=shift))
    save_json(folder / "timing.json", base)


if __name__ == "__main__":
    main()

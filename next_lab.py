"""Paired fixed-medium readouts, screening, held-out files and signal-only replay."""

from pathlib import Path
from dataclasses import replace, asdict
import json
import argparse
import numpy as np
from optical_trials import (
    Layout,
    Settings,
    Recorded,
    score,
    decode,
    readout,
    TRAIN,
    REPEAT,
    INTERLACE,
    RADIAL,
    DIAGONAL,
    T,
    Read,
    medium_for,
)

TARGET = Path(__file__).parent / "next_results"
N = 32768
SEEDS = (620551, 911117, 772109)


def payload(seed, n=N):
    return np.random.default_rng([seed, 90014]).bytes(n)


def replay(path):
    with np.load(path, allow_pickle=False) as z:
        ly = Layout(z["format"].item(), bool(z["phase_bit"]), int(z["degree"]))
        if int(z["pilot"]) != TRAIN:
            raise ValueError("unexpected pilot size")
        result = decode(z["samples"].astype(float), ly, int(z["outer_bits"]))[0]
        if result is None:
            raise ValueError("recovery failed")
        return result


def save(folder, tag):
    def serialize(data):
        out = folder / (tag + ".json")
        out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    return serialize


def trial(folder, rows, data, d, name, cfg, record=None):
    obs = readout(d, cfg).astype("float32").astype(float)
    a = score(obs, d.layout, d.outer_bits, data, len(cfg.scans))
    layout = d.layout
    a.update(
        asdict(layout),
        case=name,
        seed=d.seed,
        passes=len(cfg.scans),
        rings=cfg.rings,
        angle=cfg.angle,
        reference=cfg.reference,
        pass_offsets_nm=cfg.scans,
        field=[float(np.real(cfg.ratio)), float(np.imag(cfg.ratio))],
        ref_rms=cfg.ref_rms,
        dose_per_pass=cfg.dose,
        threshold_rms=d.read.threshold_rms,
        quantized=d.med.quantize,
        write_jitter_nm=d.med.jitter,
        order=d.read.order,
        reach=d.read.reach,
        grid=d.med.grid,
        side_phase=d.read.side_phase,
    )
    rows.append(a)
    print(
        name,
        layout.base,
        layout.degree,
        d.seed,
        a["exact"],
        a["raw_errors"],
        a["ber_percent"],
        a["after_inner"],
        a["projected_GB"],
        flush=True,
    )
    if record:
        path = folder / (record + ".npz")
        np.savez_compressed(
            path,
            samples=obs.astype("float32"),
            format=layout.base,
            phase_bit=layout.phase_bit,
            degree=layout.degree,
            pilot=TRAIN,
            outer_bits=d.outer_bits,
        )
        (folder / (record + "_original.bin")).write_bytes(data)
        if a["exact"]:
            recovered = replay(path)
            if recovered != data:
                raise AssertionError("Replayed data did not match")
            (folder / (record + "_recovered.bin")).write_bytes(recovered)
    return a


def files(folder):
    rows = []
    persist = save(folder, "files")
    for seed in SEEDS:
        data = payload(seed)
        for degree in [51, 34]:
            d = Recorded(data, Layout("extra32", False, degree), seed)
            trial(folder, rows, data, d, "quadrant", Settings())
            trial(
                folder,
                rows,
                data,
                d,
                "four rings",
                Settings(rings=True),
                "ring_" + str(degree) if seed == SEEDS[0] else None,
            )
            persist(rows)
        d = Recorded(data, Layout("small8", True), seed)
        trial(
            folder,
            rows,
            data,
            d,
            "fictional phase",
            Settings(angle=0.95, reference=True),
            "conditional_phase" if seed == SEEDS[0] else None,
        )
        persist(rows)


def superres(folder):
    rows = []
    persist = save(folder, "overlap")
    for seed in [1793, 3432, 4219]:
        data = payload(seed, 8192)
        for f in (
            ["extra32", "crowded16", "lateral16", "split32"]
            if seed == 1793
            else ["crowded16", "lateral16"]
        ):
            d = Recorded(data, Layout(f), seed)
            for tag, offset in [
                ("baseline", ((0.0, 0.0),)),
                ("same path", REPEAT),
                ("half-tick", INTERLACE),
                ("radial", RADIAL),
                ("diagonal", DIAGONAL),
            ]:
                trial(folder, rows, data, d, tag, Settings(scans=offset))
                if len(offset) > 1 and seed == 1793:
                    trial(
                        folder,
                        rows,
                        data,
                        d,
                        tag + " fixed budget",
                        Settings(scans=offset, dose=0.5),
                    )
            persist(rows)


def phases(folder):
    rows = []
    persist = save(folder, "phase")
    seed = 9035
    data = payload(seed, 8192)
    for f in ["small8", "extra32", "crowded16"]:
        d = Recorded(data, Layout(f), seed)
        for tag, cf in [
            ("intensity", Settings()),
            ("phase-sensitive", Settings(reference=True)),
            ("fixed complex mark", Settings(ratio=0.5 * np.exp(0.6j))),
            ("weaker contrast", Settings(ratio=0.864 * np.exp(-0.343j))),
        ]:
            trial(folder, rows, data, d, tag, cf)
        d = Recorded(data, Layout(f, True), seed)
        for tag, cf in [
            ("same dose", Settings(reference=True)),
            ("ideal film direct", Settings(angle=0.5)),
            ("ideal film reference", Settings(angle=0.5, reference=True)),
            ("strong phase", Settings(angle=0.95, reference=True)),
            ("reference drift", Settings(angle=0.95, reference=True, ref_rms=0.1)),
        ]:
            trial(folder, rows, data, d, tag, cf)
        persist(rows)


def stress(folder):
    rows = []
    persist = save(folder, "stress")
    seed = 64103
    # 7 RS codewords/block. Use 56 words and no final padding in the inner code.
    data = payload(seed, 12300)
    for degree in [51, 34]:
        layout = Layout("extra32", False, degree)
        r = Read()
        m = medium_for(layout.fmt)
        for case, rd, med in [
            ("control", r, m),
            (
                "finer integration",
                replace(r, order=7, reach=3),
                replace(m, grid=5, slices=8),
            ),
            ("threshold 1.5%", replace(r, threshold_rms=0.015), m),
            ("threshold 2%", replace(r, threshold_rms=0.02), m),
            ("write jitter", r, replace(m, quantize=True, jitter=T / 16)),
            ("dim return", replace(r, blank=0.018, efficiency=0.15, watts=0.0011), m),
            ("staggered neighbours", replace(r, side_phase=0.47), m),
            (
                "combined",
                replace(
                    r,
                    threshold_rms=0.015,
                    watts=0.0011,
                    blank=0.018,
                    efficiency=0.15,
                    side_phase=0.47,
                ),
                replace(m, quantize=True, jitter=T / 16),
            ),
        ]:
            d = Recorded(data, layout, seed, rd, med)
            trial(folder, rows, data, d, case, Settings(rings=True))
            if case in ("threshold 1.5%", "combined", "write jitter", "threshold 2%"):
                trial(
                    folder,
                    rows,
                    data,
                    d,
                    case + " x2",
                    Settings(rings=True, scans=INTERLACE),
                )
            persist(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["files", "phases", "superres", "stress", "all", "replay"]
    )
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path, default=Path("scratch/next"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "replay":
        doc = replay(args.input or TARGET / "ring_34.npz")
        (args.out / "recovered.bin").write_bytes(doc)
        print("replayed", len(doc), "bytes")
        return
    for func in [files, phases, superres, stress]:
        if args.mode in [func.__name__, "all"]:
            func(args.out)


if __name__ == "__main__":
    main()

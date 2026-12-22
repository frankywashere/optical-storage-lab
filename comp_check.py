"""Verify held-out file results and test a second decoder against saved waveforms."""

from multiprocessing import get_context
from pathlib import Path
import sys
import json
import csv
import numpy as np
from comp_capture import OUT, contents
from comp_joint_trials import decode_layer, Joint
from comp_retry import retry


def read_only(pool, folder, codec):
    # Neither templates, calibration nor decoder receive the material or seed.
    obs = np.concatenate(pool.map(decode_layer, [(folder, j) for j in range(4)]))
    first = codec.decode(obs)
    return first, retry(codec, obs, first)


def score(pool, root, phase, trial):
    seed = trial["seed"]
    codec = Joint(trial["width"], trial["parity"])
    off = trial["registration"]
    path = (
        root
        / phase
        / f"j{seed}_{int(trial['power'] * 10000)}_{off}_{codec.width}_{codec.parity}"
    )
    assert trial["wrong_blocks"] == 0 and not trial["wrong_file"]
    count = trial["rejected"]
    exact = trial["exact"]
    if count:
        initial, pieces = read_only(pool, path, codec)
        result = codec.recover(pieces)
        assert initial.count(None) == count
        source = contents(seed, codec)
        expected = codec.blocks(source)
        assert all(
            v is None or v == (seed, p) for v, p in zip(pieces, expected, strict=True)
        )
        exact = result == (seed, source)
        assert result is None or exact
        count = pieces.count(None)
    return dict(
        study=phase,
        seed=seed,
        layer_model_ids="/".join(str(x) for x in trial["models"]),
        power_sd_pct=trial["power"] * 100,
        offset_sd_nm=off,
        payload_bytes=trial["bytes_tested"],
        projected_GB=round(trial["gb"], 4),
        initial_rejected=trial["rejected"],
        initial_exact=trial["exact"],
        final_rejected=count,
        final_exact=exact,
    )


def table(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def baseline():
    rows = []
    for phase in ("dev", "blind"):
        for r in json.loads((OUT / (phase + ".json")).read_text()):
            for v in r["strategies"].values():
                assert v["wrong_patches"] == 0 and not v["wrong_file"]
                assert v["exact"] == (v["total"] <= 16)
            rows.append(
                dict(
                    study=phase,
                    seed=r["seed"],
                    power_sd_pct=r["power"] * 100,
                    offset_sd_nm=r["registration"],
                    **{k: t["total"] for k, t in r["strategies"].items()},
                )
            )
    table("reader", rows)


def main(folder, *phases):
    baseline()
    rows = []
    with get_context("spawn").Pool(4) as pool:
        for phase in phases:
            for s in json.loads((OUT / (phase + ".json")).read_text()):
                r = score(pool, Path(folder), phase, s)
                rows.append(r)
                print(
                    phase,
                    r["seed"],
                    r["initial_rejected"],
                    r["final_rejected"],
                    r["final_exact"],
                    flush=True,
                )
            table("joint", rows)


if __name__ == "__main__":
    main(*sys.argv[1:])

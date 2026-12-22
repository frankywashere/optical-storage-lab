"""Matched capacity challenge for the offline Swift host. No hardware access."""

import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import numpy as np
import slow_mac as mac

REFERENCE = (175, 160, 160, 150)
TIGHT = (136, 125, 125, 117)
SEED = 129000000
original_geometry = mac.geometry


def geometry(pitch):
    # Retain the existing 44/48/48/52 layer split in the tighter mixed layout.
    if pitch == TIGHT:
        return pitch, original_geometry(REFERENCE)[1]
    return original_geometry(pitch)


def main():
    source = np.random.default_rng([SEED, 91]).bytes(mac.PAYLOAD)
    assert source == (mac.OUT / "mac_reference.bin").read_bytes()
    results = []
    with tempfile.TemporaryDirectory() as temp, mp.get_context("spawn").Pool(4) as pool:
        exe = Path(temp) / "SlowHost"
        subprocess.run(
            ["swiftc", "-O", mac.BASE / "SlowHost.swift", "-o", exe], check=True
        )
        with patch.object(mac, "geometry", geometry):
            for pitch, speed in ((REFERENCE, 7.69), (TIGHT, 7.69), (125, mac.SLOW)):
                row, _ = mac.drive(
                    exe,
                    pool,
                    source,
                    SEED,
                    mac.GROUPS[1],
                    pitch,
                    speed,
                    (3.5,) * 4,
                    SEED,
                    True,
                )
                lengths, counts = geometry(pitch)
                assert sum(counts) == 192
                row["patches_per_layer"] = counts
                row["total_rejected"] = [
                    sum(x["rejected"] for x in trial["layers"])
                    for trial in row["trials"]
                ]
                print(
                    "Projected GB and rejects",
                    row["gb"],
                    row["total_rejected"],
                    flush=True,
                )
                results.append(row)
    (mac.OUT / "over_200.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

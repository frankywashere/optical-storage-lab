"""Local file round trip through the Mac host and a software model of a controller.

This never opens an optical drive. Each command refuses to replace any output.
"""

import argparse
from pathlib import Path
import multiprocessing as mp
import subprocess
import tempfile
from slow_mac import BASE, drive, from_samples, GROUPS, PAYLOAD, unpack_signal

# Fixed experimental format. Both speeds equal the reference 2x linear velocity.
PITCH = (175, 160, 160, 150)
SPEED = 7.69
WIDTHS = (3.5,) * 4
SEED = 129000000


def simulate(source, recording):
    if recording.exists():
        raise FileExistsError(recording)
    if source.stat().st_size > PAYLOAD:
        raise ValueError(f"This example holds at most {PAYLOAD:,} bytes")
    with tempfile.TemporaryDirectory() as tmp, mp.get_context("spawn").Pool(4) as pool:
        exe = Path(tmp) / "SlowHost"
        subprocess.run(["swiftc", "-O", BASE / "SlowHost.swift", "-o", exe], check=True)
        _, raw = drive(
            exe,
            pool,
            source.read_bytes(),
            SEED,
            GROUPS[1],
            PITCH,
            SPEED,
            WIDTHS,
            SEED,
            True,
        )
    raw = unpack_signal(raw)[:, :, :4].tobytes()
    with recording.open("xb") as f:
        f.write(raw)
    print("Saved simulated 8-bit detector samples", len(raw))


def recover(recording, out):
    if out.exists():
        raise FileExistsError(out)
    raw = recording.read_bytes()
    for scans in (1, 4):
        decoded, stats = from_samples(raw, PITCH, SPEED, scans, True, stored=4)
        if decoded is not None:
            _, data = decoded
            with out.open("xb") as f:
                f.write(data)
            rejected = sum(r["rejected"] for r in stats)
            print(
                f"Recovered {len(data)} bytes after {scans} scan(s), {rejected} missing patches"
            )
            return
    raise ValueError("All scan counts failed integrity checks")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("simulate", "recover"))
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    (simulate if args.operation == "simulate" else recover)(args.input, args.output)


if __name__ == "__main__":
    main()

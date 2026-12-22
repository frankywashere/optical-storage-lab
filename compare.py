"""Compare exact same input file and simulated speed across formats."""

from pathlib import Path
from run import trial, save_json
from confidence import run_frame
from medium import FORMATS
from dataclasses import replace
from optics import Read


def main():
    folder = Path(__file__).resolve().parent / "results"
    d = (folder / "soft_original.bin").read_bytes()
    rows = []
    for name in ("adaptive16", "extra32", "small8"):
        for drift in (0.01, 0.015, 0.02):
            r = replace(Read(), threshold_rms=drift)
            item = trial(d, name, 8593, "same file", receiver=r)
            item.update(threshold_rms=drift, decoder="RS")
            rows.append(item)
            item, _ = run_frame(d, FORMATS[name], 8593, read=r)
            item.update(threshold_rms=drift, decoder="inner + RS")
            rows.append(item)
            print(name, drift, "soft", item["exact"], item["projected_GB"], flush=True)
            save_json(folder / "comparison.json", rows)


if __name__ == "__main__":
    main()

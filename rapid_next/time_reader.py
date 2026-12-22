"""Time full decodes in fresh processes, with the scoring files outside the input."""

from pathlib import Path
import csv, sys, tempfile, shutil, subprocess
from time import perf_counter

HERE = Path(__file__).resolve().parent


def timed(tag, workers, mode):
    assert mode in ("reference", "fft")
    folder = HERE / "results" / tag
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        src = root / "inputs"
        src.mkdir()
        for L in range(4):
            shutil.copyfile(folder / f"passes{L}.npz", src / f"passes{L}.npz")
        product = root / "result.bin"
        command = [
            sys.executable,
            "-B",
            str(HERE / "replay.py"),
            tag,
            str(src),
            str(product),
            workers,
        ]
        if mode == "fft":
            command.append("--fft")
        t = perf_counter()
        log = subprocess.check_output(command, text=True, cwd=root)
        elapsed = perf_counter() - t
        data = product.read_bytes()
        assert len(data) == 484980
        assert data == b"".join(
            (folder / f"file{L}.bin").read_bytes() for L in range(4)
        )
        (folder / f"{mode}_replay.txt").write_text(
            log + "All 484980 bytes matched in a separate comparison.\n"
        )
        row = dict(
            tag=tag,
            workers=workers,
            mode=mode,
            verified_bytes=len(data),
            seconds=round(elapsed, 4),
            kB_s=round(len(data) / elapsed / 1000, 3),
        )
        print(row, flush=True)
        return row


if __name__ == "__main__":
    tag, workers, *modes = sys.argv[1:]
    rows = [timed(tag, workers, mode) for mode in modes]
    with (HERE / "results" / tag / "timing.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

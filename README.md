# Optical Storage Lab

Can a single 405 nm laser recover more than 128 GB from a four-layer write-once Blu-ray disc? This project simulates a candidate recording format and tests it by recovering known files.

**475.21 GB is a layout projection.** The largest verified file is 8,729,640 bytes across four simulated layers. No commercial disc has been shown to support this format. The code does not operate a drive.

[Read the research handoff](REPORT.md) · [Speed tests](spin_next/comparison.csv) · [Complete file check](spin_next/recovery.csv) · [Decoder benchmarks](sprint_next/timing.csv)

## Verify the latest result

Use Python 3.12. Run from the repository root with assertions enabled. The saved-data audit does not require a GPU or optical hardware.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r shape-requirements.txt
python -B spin_next/report.py
git diff --exit-code -- spin_next/comparison.csv spin_next/recovery.csv spin_next/layers.csv
```

Expect 21 screening conditions, 72 recovered groups, 8,729,640 verified bytes and 6.05435 projected scan days for the 1.10× trial. The audit builds the reference from its seed, checks packet snapshots and retry decisions, and repeats group recovery. It also regenerates the screening table from recorded acceptance masks. It does not repeat the optical measurements.

## Generate a fresh optical sample

Run these in a clean checkout. The smoke test generates training signals and one pair of strips on layer 0. It checks every accepted packet on the first strip. The development Mac recovered 9 of 9.

```sh
python -B region_next/blocks.py full 5 1 1 0
python -B spin_next/prepare.py smoke
python -B spin_next/smoke.py
```

## Reproduce the speed experiments

Use a disposable clone for new runs. Experiments overwrite result tables and reuse cached views. Start with empty scratch directories when changing physics, seeds or geometry. Allow several GB of disk and minutes per run. The first command uses four workers.

```sh
python -B region_next/blocks.py full 5 4 180
python -B spin_next/prepare.py
python -B spin_next/test_speed.py
python -B spin_next/test_speed.py extra
python -B spin_next/adjust_clock.py
python -B spin_next/report.py screen
```

The final four-layer replay below uses macOS, Apple Metal and Clang. It compares the decoded bytes to the included five-pulse reference. Numerical decisions and retry counts may differ with platform and software.

```sh
python -B spin_next/region.py
python -B spin_next/report.py
```

The repository includes the latest synthetic packet evidence, code and selected historical summaries. Earlier experiment notes may link to omitted recordings, archives or local workbooks. The commands above are the supported entry points for this snapshot. The large arrays are generated locally. No university equipment is needed.

"""Read-only sensitivity study for better optics and low-cost fluorescent stock.

The compact receiver in density_challenge.py has one optical parameter, CUTOFF.
Set it for a serial run and restore its original value after each set of reads.
Hold detected photons, pitch, layers, coding and signal model fixed.
"""

from pathlib import Path
import json
import numpy as np
import density_challenge as bench
from medium import T, GB_TICK
from next_lab import payload
import packet

OUT = Path(__file__).parent / "upgrade_results"
SETTINGS = [
    (405, 0.85),
    (380, 0.85),
    (375, 0.85),
    (405, 0.95),
    (405, 1.25),
    (380, 1.25),
    (355, 1.25),
    (405, 1.40),
    (355, 1.40),
    (405, 1.60),
    (405, 1.70),
    (405, 1.8),
    (405, 1.9),
    (266, 1.25),
]
SEEDS = (6149, 6481, 6501)
B = 32768


def target_ticks():
    wire = bench.inner.protect(packet.encode(bytes(B)), bench.DEGREE)
    cells = len(wire) // 6 + bench.TRAIN
    return GB_TICK * (B * 8) / cells / 1000


def optical_case(wl, na, ticks, passes=1):
    previous = bench.CUTOFF
    bench.CUTOFF = 2 * na / wl
    try:
        runs = [bench.simulate(payload(seed, B), ticks, passes, seed) for seed in SEEDS]
        return dict(
            wavelength_nm=wl,
            NA=na,
            intensity_FWHM_nm=0.514 * wl / na,
            cutoff_per_micron=1000 * bench.CUTOFF,
            nyquist_per_micron=500 / (ticks * T),
            net_GB=runs[0]["attempted_GB"],
            pitch_nm=T * ticks,
            passes=passes,
            lost_bins_percent=100 * runs[0]["fraction_frequency_bins_lost"],
            exact=sum(r["exact"] for r in runs),
            tested=len(runs),
            raw_BER_percent=float(np.mean([r["ber_percent"] for r in runs])),
            files=runs,
        )
    finally:
        bench.CUTOFF = previous


def slab(width_mm, height_mm, thickness_mm, xy_um=4.3, z_um=20.0, eff=0.75):
    # Each site and layer occupies its entire pitch, even on the boundary.
    sites = int(width_mm * 1e3 / xy_um) * int(height_mm * 1e3 / xy_um)
    layers = int(thickness_mm * 1e3 / z_um)
    return dict(
        width_mm=width_mm,
        height_mm=height_mm,
        thickness_mm=thickness_mm,
        sites_per_plane=sites,
        xy_um=xy_um,
        z_um=z_um,
        efficiency=eff,
        six_layer_raw_GB=sites * 6 / 8e9,
        six_layer_net_GB=sites * 6 * eff / 8e9,
        hypothetical_layers=layers,
        full_depth_raw_GB=sites * layers / 8e9,
        full_depth_net_GB=sites * layers * eff / 8e9,
        planes_needed_for_TB=int(np.ceil(8e12 / sites / eff)),
        xy_at_TB_um=float(np.sqrt(width_mm * height_mm * 1e6 * layers * eff / 8e12)),
    )


def film(pitch_um, side_mm=100, layers=23, eff=0.75):
    """Square binary lattice. No allowance for unusable borders or optical losses."""
    sites = int(1000 * side_mm / pitch_um) ** 2
    return dict(
        pitch_um=pitch_um,
        side_mm=side_mm,
        assumed_layers=layers,
        net_GB=sites * layers * eff / 8e9,
        layers_for_TB=int(np.ceil(8e12 / (sites * eff))),
        pitch_for_TB_um=side_mm * 1000 * np.sqrt(layers * eff / 8e12),
    )


def main():
    OUT.mkdir(exist_ok=True)
    ticks = target_ticks()
    rows = []
    settings = [(w, n, ticks, 1) for w, n in SETTINGS]
    settings.extend(
        [
            (w, n, ticks, 4)
            for w, n in [(405, 0.85), (405, 1.25), (380, 1.25), (405, 1.9)]
        ]
    )
    settings.extend(
        [
            (w, n, 2, 1)
            for w, n in [(405, 0.85), (380, 0.85), (405, 0.95), (405, 1.25), (405, 1.4)]
        ]
    )
    for w, n, q, p in settings:
        row = optical_case(w, n, q, p)
        rows.append(row)
        print(
            w,
            n,
            round(row["net_GB"]),
            p,
            round(row["intensity_FWHM_nm"], 2),
            round(row["raw_BER_percent"], 2),
            row["exact"],
            flush=True,
        )
    obj = dict(
        benchmark="64 ideal complex states, matched detection, identical photon count, 32 KiB per trial",
        target_ticks=ticks,
        sampling_NA_405=405 / (4 * ticks * T),
        band_edge_wavelength_for_NA125=4 * 1.25 * ticks * T,
        results=rows,
        film_geometry=[film(1.0), film(0.38)],
        slabs=[
            slab(*s) for s in [(100, 100, 6), (304.8, 304.8, 6), (609.6, 1219.2, 6)]
        ],
    )
    (OUT / "comparison.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

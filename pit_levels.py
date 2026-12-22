"""Does a depth label survive readout if the edges are known?

Single 25 GB-class geometry. Rectangular phase steps assigned by an ideal master.
No thermal writer, actual drive commands or evidence of height control on BD-R.
"""

from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from scipy.signal import fftconvolve
from optics import transfer, pupil
from medium import WL, PITCH

import packet

TICK = 74.5
INDEX = 1.60
WIDTH = 130.0
DEPTH = np.array([1, 3]) * WL / (8 * INDEX)
TICKS = np.pi * (58**2 - 24**2) * 1e12 / PITCH / TICK
SEEDS = [2257, 7018, 9355]
NBYTES = 211
PHOTONS = 50000


@lru_cache(maxsize=8)
def responses(order=6, reach=10):
    # Integrate the response to one tick of a pit over its full rectangular area.
    # Marks and illumination both symmetric about the track centre, so the two
    # radial halves are identical at each tangential pupil position.
    x, y = np.meshgrid(
        ((np.arange(8) + 0.5) / 8 - 0.5) * TICK,
        ((np.arange(12) + 0.5) / 12 - 0.5) * WIDTH,
    )
    offsets = TICK * np.arange(-reach, reach + 1)
    k = transfer(
        x.ravel()[None, :] - offsets[:, None],
        y.ravel()[None, :],
        TICK * WIDTH / x.size,
        order,
    )
    return k.sum(axis=1), 2 * pupil(order)[2]


def reflected(field, order=6, reach=10):
    k, w = responses(order, reach)
    padded = np.pad(field, reach, mode="wrap")
    e = 1 + fftconvolve(padded[:, None], k, mode="valid", axes=0)
    return np.einsum("ijk,k->ij", abs(e.reshape(len(field), 2, -1)) ** 2, w)


def mark(h):
    return np.exp(4j * np.pi * INDEX * h / WL) - 1


def trial(seed, spread=0.0, flat=False, order=6, reach=10):
    payload = np.random.default_rng([seed, 4]).bytes(NBYTES)
    bits = packet.encode(payload)
    rng = np.random.default_rng([seed, 15])
    # Synthetic lengths only, not the real Blu-ray modulation code.
    allowed = np.arange(2, 9)
    weights = 0.62**allowed
    lengths = rng.choice(allowed, size=(len(bits), 2), p=weights / weights.sum())
    starts = np.r_[0, lengths.sum(axis=1).cumsum()[:-1]]
    ends = starts + lengths[:, 0]
    h = np.full(len(bits), DEPTH[0]) if flat else DEPTH[bits]
    h = h + rng.normal(size=h.size) * spread
    field = np.repeat(
        np.column_stack([mark(h), np.zeros_like(h)]).ravel(), lengths.ravel()
    )
    light = reflected(field, order, reach)
    counts = rng.poisson(PHOTONS * light)
    diff = counts[:, 0] - counts[:, 1]
    # Compare the signals at the two known boundaries. Polarity calibrated
    # with a single shallow pit, independent of the recorded bits.
    sig = diff[starts] + diff[starts - 1] - diff[ends - 1] - diff[ends % len(field)]
    test = np.zeros(48, complex)
    test[20:25] = mark(DEPTH[0])
    d = reflected(test, order, reach) @ np.array([1.0, -1.0])
    ref = d[19] + d[20] - d[24] - d[25]
    prediction = (sig * ref < 0).astype(np.uint8)
    try:
        ok = packet.decode(prediction) == payload
    except ValueError:
        ok = False
    return dict(
        seed=seed,
        sd_nm=spread,
        one_depth=flat,
        order=order,
        reach=reach,
        bytes=NBYTES,
        depth_bits=len(bits),
        raw_errors=int(np.count_nonzero(prediction != bits)),
        exact=ok,
        mean_ticks_per_pair=len(field) / len(bits),
    )


def calculate():
    ticks_gb = TICKS / 8e9
    return dict(
        tick_nm=TICK,
        track_nm=PITCH,
        single_layer_ticks=TICKS,
        two_height_nm=DEPTH.tolist(),
        hypothetical_index=INDEX,
        assumed_width_nm=WIDTH,
        blank_counts_per_tick=PHOTONS,
        maximum_extra_raw_GB_2T_marks_and_2T_spaces=ticks_gb / 4,
        example_extra_raw_GB_7T_pair=ticks_gb / 7,
        trials=[
            trial(s, sigma, flat, order, reach)
            for flat, sigma, order, reach in [
                (True, 0, 6, 10),
                (False, 0, 6, 10),
                (False, 5, 6, 10),
                (False, 10, 6, 10),
                (False, 15, 6, 10),
                (False, 0, 8, 14),
            ]
            for s in SEEDS
        ],
    )


if __name__ == "__main__":
    result = calculate()
    out = Path(__file__).parent / "pit_results"
    out.mkdir(exist_ok=True)
    (out / "depth.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for x in result["trials"]:
        print(x["one_depth"], x["sd_nm"], x["order"], x["raw_errors"], x["exact"])

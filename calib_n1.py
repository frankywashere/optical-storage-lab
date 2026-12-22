"""Ideal 2× 8T mark with long neighboring spaces, Sony SONY-NQ1-001.

https://goughlui.com/2024/10/21/experimenting-with-bdxl-part-1-the-media/
Sony QL dump, first format-4 DI per layer at offsets 0, 0xe0, 0x1c0, 0x2a0.
https://kikakurui.com/x6/X6231-2017-01.html
JIS X 6231 §§15.8.3.3, F.1–2 (Fig. F.1 p. 232), G.3 p. 240.
An ideal rectangular waveform inferred from medium metadata. The actual
analog edges, context of random data and individual drive tuning are unknown.
"""

import numpy as np

# By layer, normalized constants decoded from DI bytes 36 and 39.
_RHO = (115 / 100, 110 / 100, 114 / 100, 109 / 100)
_SPACE = (42 / 200, 61 / 200, 60 / 200, 61 / 200)
# Byte 58 upper five bits / 32. Byte 63 signed upper seven bits / 32.
_LAST_WIDTH = (16 / 32, 14 / 32, 14 / 32, 14 / 32)
_SPACE_START = (8 + 20 / 32, 8 + 18 / 32, 8 + 22 / 32, 8 + 22 / 32)


def waveform(layer, t, ratio=1.0):
    """Return power / P_IND at times t in T from the start of the NRZI mark.

    ratio = test peak power / P_IND. Follow the manufacturer's G.3 fit
    convention. During a sweep the cooling level stays fixed at εC × ρ.
    """
    if layer not in (0, 1, 2, 3):
        raise ValueError("Expected a layer index between 0 and 3")
    t = np.asarray(t, dtype=float)
    # For an 8T mark bracketed by >=5T spaces, DI offsets are zero.
    # Byte 47 dTtop=14/32, byte 52 Ttop=30/32, byte 42 TMP=16/32,
    # byte 55 dTLP=0. Advances are subtracted from the nominal times.
    first = 1 - 14 / 32
    end = 7 + _LAST_WIDTH[layer]
    on = (t >= first) & (t < first + 30 / 32)
    for start in range(2, 7):
        on |= (t >= start) & (t < start + 16 / 32)
    on |= (t >= 7) & (t < end)
    cooling = (t >= end) & (t < _SPACE_START[layer])
    # Bias and cooling ratios are both 1/200 (bytes 37 and 38).
    return np.where(
        on,
        ratio,
        np.where(
            cooling,
            _RHO[layer] / 200,
            np.where((t >= first) & (t < end), ratio / 200, ratio * _SPACE[layer]),
        ),
    )

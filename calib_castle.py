"""Ideal 8T calibration waveform for one Sony SONY-NQ1-001 sample at 4x.

Numerical fields from the first 4x DI unit per layer (offsets 0x0380, 0x0460,
0x0540, 0x0620) in the Sony 128 GB quad layer dump, 3BNR4VAPS4
https://goughlui.com/2024/10/21/experimenting-with-bdxl-part-1-the-media/
JIS X 6231 §15.8.3.4, Annex F.3 (Fig F.4), G.3
https://kikakurui.com/x6/X6231-2017-01.html

This is a model for long preceding and following spaces. Transition times
are ideal 50% crossings. No rise/fall dynamics, timing errors, controller
compensation or mixed random run lengths. No hardware interaction.
"""

import numpy as np

# Each row L0 to L3 holds DI fields at byte indices
#  36, 37, 38, 39, 46, 51, 54, 56, 61.
# §15.8.3.4 labels byte 37 epsilon_BW. Fig F.4 uses middle power PM
# instead of a bias between pulses. We infer this field provides PM/PW
# because the other ratios already encode PC and PS and there is no other
# middle power field. For comparison, JIS X 6230 (25/50 GB, p. 107) assigns
# epsilon_M to the identical position in the Castle OPC block (byte 51).
# https://kikakurui.com/x6/X6230-2017-01.html
# The manufacturer's actual drive waveform is unknown.
_FIELDS = (
    (124, 146, 1, 60, 64, 88, 196, 112, 168),
    (135, 147, 1, 67, 72, 80, 204, 96, 160),
    (114, 146, 1, 66, 72, 84, 200, 96, 148),
    (130, 147, 1, 71, 72, 84, 200, 96, 148),
)


def edges(layer, fields=_FIELDS):
    """Transition times in channel clocks relative to the nominal mark start."""
    if layer not in range(len(fields)):
        raise ValueError("Unknown recording layer")
    a, b, c, d, e = fields[layer][4:]

    # Drop low reserved bits. Three offsets are signed, the widths unsigned.
    # Positive offsets advance edges. The four timing references in Fig F.4
    # are the mark start, the first falling clock edge and the last two edges.
    def offset(value, shift):
        signed = value - 256 if value >= 128 else value
        return (signed >> shift) / 32.0

    start = 1.0 - offset(a, 2)
    end_top = start + (b >> 1) / 32.0
    cool = 7.0 - offset(c, 1)
    last = cool - (d >> 2) / 32.0
    space = 8.0 - offset(e, 1)
    return np.array([start, end_top, last, cool, space])


def waveform(layer, t, power_ratio=1.0, fields=_FIELDS):
    """Ideal light power divided by P_IND at t in units of T (one channel bit).

    G.3 changes peaks, middle and spaces together in the 0.9–1.1 fit window.
    Cooling stays at P_CO = epsilon_C * rho * P_IND. To sweep power use
    power_ratio, e.g. 1.05. Outside the pulse this returns space power.
    """
    transitions = edges(layer, fields)
    rho, mid, cool, space = fields[layer][:4]
    peak = float(power_ratio)
    ps = peak * space / 200
    pm = peak * mid / 200
    pc = (cool / 200) * (rho / 100)
    values = np.array([ps, peak, pm, peak, pc, ps])
    return values[np.searchsorted(transitions, np.asarray(t), side="right")]

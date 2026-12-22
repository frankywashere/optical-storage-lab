"""Estimate local standard-pattern sensitivities on a published retail QL sample.

Published numerical fields from the Sony 3BNR4VAPS4 / SONY-NQ1-001 dump
https://goughlui.com/2024/10/21/experimenting-with-bdxl-part-1-the-media/
JIS X 6231 §§15.8.3.3–.4, .6, Annex G.2–G.3 and I.6
https://kikakurui.com/x6/X6231-2017-01.html
No laser controls. Power values are disc information and model coefficients.
"""

from pathlib import Path
import json

# Speed, layer, unsigned fields at byte 33:34 (big endian), 35, 40, 36
# for consecutive 112-byte units from the Sony sample. Preserve both entries.
records = [
    [2, 0, 298, 88, 28, 115],
    [2, 0, 298, 88, 28, 115],
    [2, 1, 332, 81, 28, 110],
    [2, 1, 332, 81, 28, 110],
    [2, 2, 337, 74, 28, 114],
    [2, 2, 337, 74, 28, 114],
    [2, 3, 290, 87, 29, 109],
    [2, 3, 290, 87, 29, 121],
    [4, 0, 341, 82, 29, 124],
    [4, 0, 341, 82, 29, 113],
    [4, 1, 392, 78, 29, 135],
    [4, 1, 392, 78, 29, 112],
    [4, 2, 396, 75, 29, 114],
    [4, 2, 396, 75, 29, 114],
    [4, 3, 327, 84, 29, 130],
    [4, 3, 327, 84, 29, 124],
]


def relative_contrast(kappa, power_ratio):
    """Corrected 8T modulation divided by its fitted value at P_IND."""
    if not 0.9 <= power_ratio <= 1.1:
        raise ValueError("outside the manufacturer's nominal calibration interval")
    return (kappa - 1 / power_ratio) / (kappa - 1)


def main():
    print("speed layer P_IND_mW m_IND_pct kappa P_thr_fit_mW relative_mconv_at_+1pct")
    assert len(records) == 16
    for first, second in zip(records[::2], records[1::2]):
        assert first[:5] == second[:5]
        speed, layer, p, m, k = first[:5]
        kappa = k / 20
        assert relative_contrast(kappa, 1) == 1
        print(
            f"{speed}x L{layer} {p / 20:.2f} {m / 2:.1f} {kappa:.2f} {p / k:.2f} {relative_contrast(kappa, 1.01):.6f}"
        )
    folder = Path(__file__).resolve().parent / "drive_results"
    data = json.loads((folder / "selected.json").read_text())
    active = sorted(p for p in data["relative_levels"] if p > 0)
    # Even allowing a free multiplicative conversion of normalized power
    # to mW, no more than this many commands fit the relative interval.
    span = 1.1 / 0.9
    max_fit = max(sum(lo <= p <= lo * span for p in active) for lo in active)
    print(
        f"Design {data['design']['speed']:.2f} m/s. Active power ratio {active[-1] / active[0]:.4f}, interval ratio {span:.4f}, best coverage {max_fit}/{len(active)}."
    )
    assert len(active) == 7 and max_fit == 4


if __name__ == "__main__":
    main()

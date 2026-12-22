"""Exact word counts and noiseless limits for a fixed BDXL groove geometry.

Only the 2T to 8T run-length rule is imposed. These are mathematical
comparisons, not the full Blu-ray encoder or estimates of reliability.
"""

import json
from math import ceil, pi
from pathlib import Path

TICKS = 4 * pi * (58**2 - 24**2) * 1e12 / (320 * 58.26)
FRAMED_GB = TICKS * 211 / 2040 / 1e9
RUNS = range(2, 9)


def words(n, states=1, *, paired=False):
    """Start on a mark boundary, finish after a whole run or whole pair."""
    # A first mark of length r offers 'states' choices. A gap has one.
    # At length zero a missing final gap would violate the paired rule.
    mark, gap = [1], [0 if paired else 1]
    for t in range(1, n + 1):
        mark.append(states * sum(gap[t - r] for r in RUNS if r <= t))
        gap.append(sum(mark[t - r] for r in RUNS if r <= t))
    return mark[n]


def states_for_rate(b):
    """For rate b, the weighted mark+gap generating function must equal 1."""
    return 1 / sum(2 ** (-b * r) for r in RUNS) ** 2


def rate(states):
    lo, hi = 0.0, float(states.bit_length() + 1)
    for _ in range(70):
        mid = (lo + hi) / 2
        if states_for_rate(mid) < states:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def limit(b):
    return dict(bits_per_tick=b, gross_GB=b * TICKS / 8e9, framed_GB=b * FRAMED_GB)


def report():
    return {
        "scope": [
            "Four annuli from 24 to 58 mm, 320 nm tracks, 58.26 nm clock.",
            "Decimal GB. Framing uses 211 payload bytes per 2040 coded bits. No spare area or sync cost.",
            "The 128 GB stock rating already includes standard overhead. The 17PP comparison substitutes the experimental packet overhead.",
            "The uniform binary grid allows any string of 2T cells, even where merging would violate the maximum run.",
            "Run counts begin at a known mark and end at a run boundary. Paired words always end on a gap.",
            "Only lengths 2T through 8T. Repeated-short-run, parity, sync and other format rules omitted.",
            "Each independently distinguishable shape is available at every mark length, at no added cost. Gaps carry only length.",
            "Asymptotic rate b solves states times (sum of 2^(-b*r) over r=2..8)^2 = 1.",
            "Noiseless mathematical limits for this specific family. No land rows, fractional edge shifts or within-mark data.",
        ],
        "nominal_GB": 128,
        "ticks": TICKS,
        "uniform_2T": limit(0.5),
        "17PP_modulation": limit(2 / 3),
        "finite_counts": [
            dict(
                ticks=t,
                uniform_2T=2 ** (t // 2),
                runs=words(t),
                whole_pairs=words(t, paired=True),
                whole_pair_bits=words(t, paired=True).bit_length() - 1,
            )
            for t in (12, 24, 48, 96)
        ],
        "levels_per_mark": [
            dict(states=s, **limit(rate(s)))
            for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
        ],
        "minimum_states_for_500GB": ceil(states_for_rate(500 / FRAMED_GB)),
    }


if __name__ == "__main__":
    out = Path(__file__).parent / "shape_results" / "control.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report(), indent=2) + "\n")

"""Use two sacrificial training patches to estimate a slow change in delivered dose."""

import json
from dataclasses import replace
import numpy as np
from drive_refine import OUT, best
from drive_write import sample
from drive_channel import train, capture, test, observe
from drive_search import evaluate

# The first and second known patterns are charged against the 4% reserve.
PROBE = 73500


def control_models(d):
    candidates = np.arange(0.92, 1.101, 0.002)
    traces = []
    for g in candidates:
        # A precomputed response curve for the known pattern, no access to
        # the unknown data. Interrogate the reader at a fixed nominal exposure.
        sim = replace(d, gain=g, noise=0.0, jitter=0.0)
        traces.append(observe(sim, sample(sim, PROBE)[3], None).ravel())
    return candidates, np.array(traces)


def match(trace, models):
    candidates, x = models
    y = trace.ravel()
    s = np.einsum("ij,j->i", x, y) / np.einsum("ij,ij->i", x, x)
    err = np.mean((s[:, None] * x - y[None, :]) ** 2, axis=1)
    index = np.argmin(err)
    return float(candidates[index]), float(s[index])


def run():
    d = replace(best(1, 180), layer=0)
    models = control_models(d)
    results = []
    for g, light in [(1.0, 1.0), (1.01, 1.0), (1.021**3, 1.021**6), (0.95, 0.91)]:
        probe = capture(replace(d, gain=g), PROBE)[0] * light
        inferred, adjust = match(probe, models)
        # Compensate the next writes. The second pattern trains the reader at
        # the new setting. The reader never sees the actual gain g or light.
        actual = replace(d, gain=g / inferred)

        def corrected(seed):
            r = capture(actual, seed)
            return (r[0] * light / adjust, *r[1:])

        rx = train(d, records=[corrected(PROBE + 1)])
        tests = [test(d, rx, corrected(seed)) for seed in range(640982, 640994)]
        ok = sum(t["ok"] for t in tests)
        results.append(
            dict(
                actual=g,
                inferred=inferred,
                read_scale=light,
                estimated_scale=adjust,
                success=ok,
                trials=tests,
            )
        )
        print("feedback", g, inferred, light, adjust, ok, flush=True)
    (OUT / "feedback.json").write_text(json.dumps(results, indent=1) + "\n")
    checks = {}
    for label, opts in [
        ("calibrated", {}),
        ("equal_on_levels", dict(strategy="equal_hot")),
        ("spacing_equal_areas", dict(gamma=1.0)),
        ("no_stagger", dict(stagger=False)),
    ]:
        r = evaluate(replace(d, **opts), range(350000, 350032))
        print(label, r["success"], r["ber"], flush=True)
        checks[label] = r
    (OUT / "controls.json").write_text(json.dumps(checks, indent=1) + "\n")


if __name__ == "__main__":
    run()

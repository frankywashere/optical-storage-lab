"""Bounded, equal-dose offset scan experiment using synthetic land and groove rows."""

from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from scipy import fft

import land500 as L
from land_decode import features
import packet

OUT = Path(__file__).parent / "drive_results" / "offset.json"
# Coordinates are in eighths of the along-track cell and radial row pitch.
SCANS = {
    "centre": ((0, 0),),
    "repeat": ((0, 0), (0, 0)),
    "clock": ((-2, 0), (2, 0)),
    "radial": ((0, -2), (0, 2)),
    "diagonal": ((-2, -2), (2, 2)),
}
C = 0.6 * np.exp(0.31j * np.pi) - 1
EQ = 32
LOCAL = 12
SEEDS = (
    list(range(50030, 50030 + EQ))
    + list(range(60015, 60015 + LOCAL))
    + list(range(76100, 76130))
)


def parts(c, mask):
    """Return a blank-stripe contribution and the two blurred changes."""
    s = c.res
    h = L.response(c.dx, c.dy, s, c.read_hole)
    row = np.arange(len(mask)) % (2 * s)
    f = np.clip(s / 2 + 0.5 - abs(row - s), 0, 1)[:, None]

    def blur(x):
        return fft.irfft2(fft.rfft2(x) * h)

    return blur(np.broadcast_to(f, mask.shape)), blur(mask), blur(mask * f)


def subsample(a, c, offset):
    s = c.res
    assert s % 8 == 0
    x, y = offset
    i, j = np.indices(L.SHAPE)
    return a[
        (i * s + y * s // 8) % len(a),
        (j * s + (i % 2) * c.stagger * s // 2 + x * s // 8) % a.shape[1],
    ]


def detect(parts_at_offset, phase, budget, rng, drift=0, fresh=False):
    f, m, mf = parts_at_offset
    v = np.exp(1j * np.deg2rad(phase)) - 1
    blank = 1 + v * f
    reference = blank
    if drift:
        actual = np.full((len(f), 1, 1), float(phase))
        actual[EQ + LOCAL :] += drift
        v = np.exp(1j * np.deg2rad(actual)) - 1
        blank = 1 + v * f
        if fresh:
            reference = blank
    brightness = abs(blank + C * (m + v * mf)) ** 2
    if budget:
        brightness = rng.poisson(budget * brightness) / budget
    return L.invert(brightness / abs(reference) ** 2, C)


def samples(c, seeds):
    """Use each file, surface, and write error realization across all scans and phases."""
    offsets = sorted(set(sum(SCANS.values(), ())))
    files, bits, levels = [], [], []
    obs = {k: [] for k in offsets}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        src = [rng.bytes(L.B) for _ in range(c.bits)]
        b = np.column_stack([packet.encode(a) for a in src])
        x = L.pack(b)
        surf = L.write(c, x, rng)
        components = parts(c, surf)
        files.append(src)
        bits.append(b)
        levels.append(x)
        for k in offsets:
            obs[k].append([subsample(a, c, k) for a in components])
    return (
        files,
        np.stack(bits),
        np.stack(levels),
        {k: np.stack(v).swapaxes(0, 1) for k, v in obs.items()},
    )


def freq(a):
    # Split the even/odd row pairs, like land500.split_fft, preserving batch axis.
    return np.moveaxis(fft.fft2(np.stack((a[:, ::2], a[:, 1::2]), axis=1)), 1, -1)


def inverse(a):
    return (
        fft.ifft2(a.transpose(2, 3, 0, 1))
        .real.transpose(0, 2, 1, 3)
        .reshape(-1, *L.SHAPE)
    )


def equalize(observations, x, n=EQ):
    # Only training labels are used, before the first EQ samples end.
    y = np.concatenate([freq(a) for a in observations], axis=-1).transpose(1, 2, 0, 3)
    truth = freq(x[:n]).transpose(1, 2, 0, 3)
    coef = np.linalg.pinv(y[:, :, :n], rcond=1e-9) @ truth
    return inverse(y[:, :, EQ:] @ coef), coef


def correct(z, x, bits, separate=True, optic=None):
    """Fit a polynomial residual on a second set of independent training patches."""
    fit = np.vstack([features(v, bits) for v in z[:LOCAL]])
    delta = x[EQ : EQ + LOCAL] - z[:LOCAL]
    if optic is not None:
        # Recover the apparent error before optical deconvolution. A local
        # distortion there can look like a long ringing tail after deconvolution.
        d = freq(delta).transpose(1, 2, 0, 3)
        delta = inverse(d @ np.linalg.pinv(optic, rcond=1e-7))
    delta = delta.ravel()
    n = 2 if separate else 1
    beta = []
    for j in range(n):
        idx = (np.arange(len(fit)) // L.SHAPE[1]) % n == j
        a = fit[idx]
        gram = np.einsum("ni,nj->ij", a, a)
        rhs = np.einsum("ni,n->i", a, delta[idx])
        beta.append(np.linalg.solve(gram + 1e-6 * np.eye(len(rhs)), rhs))
    w = np.array(beta)[(np.arange(L.N) // L.SHAPE[1]) % n]
    residual = np.array(
        [np.einsum("ij,ij->i", features(v, bits), w).reshape(L.SHAPE) for v in z]
    )
    if optic is not None:
        spatial = inverse(freq(residual).transpose(1, 2, 0, 3) @ optic)
        return correct(z + spatial, x, bits)
    return (z + residual)[LOCAL:]


def evaluate(
    c,
    data,
    phase,
    name,
    decoder="split",
    seeds=SEEDS,
    noise_start=88010,
    drift=0,
    fresh=False,
):
    files, bits, x, obs = data
    scans = SCANS[name]
    budget = c.counts / len(scans)
    measured = [
        detect(
            obs[offset],
            phase,
            budget,
            np.random.default_rng(noise_start + i),
            drift,
            fresh,
        )
        for i, offset in enumerate(scans)
    ]
    fit_count = 10 if decoder == "prior" else EQ
    z, w = equalize(measured, x, fit_count)
    if decoder == "prefilter" and len(scans) > 1:
        raise ValueError("requires a centred scan")
    recovered = correct(
        z,
        x,
        c.bits,
        decoder not in ("shared", "prior"),
        w if decoder == "prefilter" else None,
    )
    trials = []
    for i, p in enumerate(recovered, EQ + LOCAL):
        marks = np.rint(p).clip(0, 2**c.bits - 1).astype(int)
        decisions = L.unpack(marks, c.bits)
        good = 0
        for b, src in zip(decisions.T, files[i]):
            try:
                good += int(packet.decode(b) == src)
            except ValueError:
                pass
        trials.append(
            dict(
                seed=seeds[i],
                files=good,
                errors=int((bits[i] != decisions).sum()),
                exact=good == c.bits,
            )
        )
    return dict(
        name=name,
        phase_deg=phase,
        decoder=decoder,
        training_patches=fit_count + LOCAL,
        per_scan_counts=budget,
        passes=len(scans),
        scan_rate_MBps=c.rate / len(scans),
        recovered=sum(t["exact"] for t in trials),
        raw_ber=sum(t["errors"] for t in trials) / (c.bits * L.N * len(trials)),
        trials=trials,
    )


def configs():
    a = L.Case(
        500, 4, stagger=True, write_hole=0.68, photons=2800000, jitter=1, dose=0.003
    )
    return {
        "275": L.Case(275, 2, stagger=True),
        "350": replace(a, gb=350, bits=3, photons=120000, jitter=3, dose=0.01),
        "500_high": a,
        "500_normal": replace(a, photons=175000, jitter=3, dose=0.01),
    }


def main():
    out = dict(
        scans=SCANS,
        eq_train=SEEDS[:EQ],
        correction_train=SEEDS[EQ : EQ + LOCAL],
        tests=SEEDS[EQ + LOCAL :],
        cases={},
    )
    for tag, c in configs().items():
        data = samples(c, SEEDS)
        runs = []
        for phase in [0, 30, 60, 90]:
            for name in ("prior", "shared", "prefilter", *SCANS):
                rec = evaluate(
                    c,
                    data,
                    phase,
                    name if name in SCANS else "centre",
                    "split" if name in SCANS else name,
                )
                runs.append(rec)
                print(
                    tag,
                    phase,
                    name,
                    rec["recovered"],
                    round(100 * rec["raw_ber"], 4),
                    flush=True,
                )
        out["cases"][tag] = dict(case=asdict(c), dx=c.dx, dy=c.dy, runs=runs)
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(out, indent=1) + "\n")


def sweep():
    """A fixed, finite density sweep with three-bit sites, followed by fresh holdouts."""
    configs_all = configs()
    base = configs_all["350"]
    candidates = (
        [("275", configs_all["275"])]
        + [(str(gb), replace(base, gb=gb)) for gb in (350, 375, 400, 425, 450)]
        + [
            ("500_high", configs_all["500_high"]),
            ("500_normal", configs_all["500_normal"]),
        ]
    )
    # No seed reuse from the main study. The second set of test patches
    # is reserved for checking the chosen 30-degree spacing after the sweep.
    seeds = list(range(157300, 157300 + EQ + LOCAL + 25))
    out = dict(sweep={}, holdout={})
    selected = None
    for tag, c in candidates:
        data = samples(c, seeds)
        runs = []
        for phase in [0, 30, 60]:
            rec = evaluate(c, data, phase, "centre", "prefilter", seeds, 245100)
            runs.append(rec)
            print(
                tag,
                phase,
                rec["recovered"],
                len(rec["trials"]),
                round(rec["raw_ber"] * 100, 4),
                flush=True,
            )
            if phase == 30 and tag.isdigit() and rec["recovered"] == 25:
                selected = tag
        out["sweep"][tag] = dict(case=asdict(c), dx=c.dx, dy=c.dy, runs=runs)
    out["selected"] = selected
    seeds = list(range(181850, 181850 + EQ + LOCAL + 100))
    for tag, c in candidates:
        if tag not in {selected, "500_high", "500_normal"}:
            continue
        data = samples(c, seeds)
        runs = []
        for mode in ["prior", "shared", "split", "prefilter"]:
            rec = evaluate(c, data, 30, "centre", mode, seeds, 256100)
            runs.append(rec)
            print(
                "holdout",
                tag,
                mode,
                rec["recovered"],
                len(rec["trials"]),
                round(rec["raw_ber"] * 100, 4),
                flush=True,
            )
        out["holdout"][tag] = dict(case=asdict(c), dx=c.dx, dy=c.dy, runs=runs)
    OUT.parent.mkdir(exist_ok=True)
    (OUT.parent / "offset_sweep.json").write_text(json.dumps(out, indent=1) + "\n")


def calibration():
    seeds = list(range(208300, 208300 + EQ + LOCAL + 30))
    out = {}
    for tag in ("350", "500_high"):
        c = configs()[tag]
        samples_all = samples(c, seeds)
        cases = []
        for drift in (0, 1, 2, 5, -5):
            for fresh in [False, True] if drift else [False]:
                run = evaluate(
                    c,
                    samples_all,
                    30,
                    "centre",
                    "prefilter",
                    seeds,
                    294500,
                    drift,
                    fresh,
                )
                cases.append(dict(**run, drift_deg=drift, refresh_blank=fresh))
                print(
                    tag,
                    drift,
                    fresh,
                    run["recovered"],
                    round(run["raw_ber"] * 100, 4),
                    flush=True,
                )
        out[tag] = cases
    OUT.parent.mkdir(exist_ok=True)
    (OUT.parent / "offset_calibration.json").write_text(
        json.dumps(out, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
    sweep()
    calibration()

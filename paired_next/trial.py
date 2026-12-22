"""Test on fresh encoded packets, isolating the receiver from simulated ground truth."""

import numpy as np
from framed import (
    Frame,
    Receiver,
    layout,
    MARK,
    DEV,
    align,
    advance,
    perfect,
    power_ref,
    fill,
    write,
    capture,
)
from paired_channel import powers
from paired_powerblind.fixed import fixed
from collections import defaultdict
import time


def signals(raw, dt, frame, plan, controls):
    sync, idx, strength = align(raw, frame, plan.pitch)
    got = {"sync": sync}
    if controls:
        got["perfect"] = advance(perfect(raw, dt))
        got["lost"] = advance(raw.mean(0))
    return got, idx, strength


def evaluate(
    mid,
    profile="dense",
    kind="fixed",
    n=2,
    seed=510002,
    span=1,
    height=1,
    bow=0.03,
    radial=0.0,
    fine=False,
    controls=True,
    save=None,
    side=False,
):
    frame = Frame(span, height)
    plan = layout(mid, profile, fine)
    rx = Receiver(frame)
    pilots = defaultdict(list)
    totals = defaultdict(lambda: np.zeros(3, int))
    strengths = []
    estimates = []
    delayerr = []
    extra = 0
    clips = 0
    if kind == "fixed":
        bank = fixed(plan.j)
    elif kind == "tuned":
        bank = powers(plan) * power_ref(mid)
    else:
        from probe import calibrate

        bank, extra, clips = calibrate(plan, frame, kind, seed, bow)
    assert np.all(np.diff(bank, axis=-1) > 0)
    captured = []
    trainx = []
    sources = []
    for i in range(5 + n):
        rng = np.random.default_rng([seed, i])
        x, data = fill(
            frame,
            None
            if i < 5
            else (plan.size, plan.j * 1000000 + (i - 5) * len(frame.slices)),
            rng,
        )
        cmd = bank[x] if bank.ndim == 1 else bank[np.arange(len(x))[:, None] % 2, x]
        base, cl = write(plan, frame, x, cmd, rng, radial if i >= 5 else 0.0)
        clips += cl
        raw, dt = capture(plan, base, rng, bow, span)
        if save is not None:
            captured.append(raw.astype(np.float32))
            if i < 5:
                trainx.append(x.astype(np.uint8))
            else:
                sources.extend(f[4:] for f, _ in data)
        sigs, where, cs = signals(raw, dt, frame, plan, controls)
        true = dt[:, :, frame.anchors * 4 + (len(MARK) - 1) * 2]
        delayerr.append((where - true).ravel() * plan.pitch / 4.0)
        strengths.append(cs.ravel())
        if i < 5:
            for mode, sig in sigs.items():
                if mode != "lost":
                    pilots[mode].append((sig, x))
            continue
        if i == 5:
            models = {m: rx.fit(p) for m, p in pilots.items()}
        for mode, sig in sigs.items():
            model = models["sync" if mode == "lost" else mode]
            out = rx.read(sig, model, plan.size)
            reads = [(mode, out)]
            if side and mode == "sync":
                from sideways import search

                estimate, corrected = search(rx, sig, model, plan.size)
                estimates.append(estimate)
                reads.append(("side", corrected))
            for key, packets in reads:
                for (f, code), (u, ll) in zip(data, packets, strict=True):
                    totals[key] += np.array(
                        [
                            int(u == f),
                            int(u is not None and u != f),
                            np.sum(code != (ll < 0)),
                        ]
                    )
    if save is not None:
        save.append((np.stack(captured), np.stack(trainx), b"".join(sources)))
    errors = np.hstack(delayerr)
    q = np.hstack(strengths)
    count = n * len(frame.slices)
    return [
        dict(
            mid=mid,
            layer=plan.j,
            profile=profile,
            kind=kind,
            mode=mode,
            seed=seed,
            span=span,
            height=height,
            bow=bow,
            radial=radial,
            fine=int(fine),
            pitch=plan.pitch,
            looks=plan.looks,
            user=plan.size - 4,
            extra=extra,
            gb=frame.gb(plan, extra),
            files=count,
            exact=val[0],
            wrong=val[1],
            ber=val[2] / (count * 6120),
            clips=clips,
            headers=len(q),
            low=min(q),
            err_bias_nm=errors.mean(),
            err_sd_nm=errors.std(),
            slips=int((abs(errors) > plan.pitch / 2).sum()),
            peak=bank.max(),
            choice=" ".join(map(str, estimates)) if mode == "side" else "",
            powers=" ".join("%.7f" % a for a in bank.ravel()),
        )
        for mode, val in totals.items()
    ]


if __name__ == "__main__":
    for mid in DEV[:1] + [150]:
        for pr in ["dense", "stress"]:
            t = time.monotonic()
            for r in evaluate(mid, pr, n=3):
                print(
                    mid,
                    pr,
                    r["mode"],
                    r["exact"],
                    r["files"],
                    round(r["ber"], 5),
                    r["gb"],
                    r["err_bias_nm"],
                    r["err_sd_nm"],
                    r["low"],
                    r["slips"],
                    r["clips"],
                    flush=True,
                )
            print(time.monotonic() - t, flush=True)

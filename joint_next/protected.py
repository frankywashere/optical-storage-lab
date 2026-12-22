"""Exercise both optical readers on a single recording with real packet-level recovery."""

from experiment import Joint
from capture import np, Weave, f, fmt, select, calibration, HERE, path
from protect import contents, restore, LANES, N, K
from multiprocessing import get_context
import csv, time


def evaluate(mid):
    seed = 7110000 + mid
    pitch, size = 160, 600
    plan = fmt(mid, "buffered", pitch, size, False)
    assert path(f.MAP[mid], plan.dx).is_file()
    select(20)
    frame = Weave(3)
    powers, extra, clips = calibration(plan, frame, "soft", seed, 0.03)
    assert extra == 2 and np.all(np.diff(powers, axis=1) > 0)
    truth, tx = contents(seed, size - 4)
    answers = []
    pilots = []
    signals = []
    slips = 0
    low = 1.0
    for j in range(-5, N):
        rng = np.random.default_rng([seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        if j >= 0:
            for lane, window in enumerate(frame.slices):
                pkt = (plan.j * 1000000 + j * LANES + lane).to_bytes(4, "big") + tx[
                    lane
                ][j]
                x[window] = f.encoded(pkt, 3)[0]
        cmd = powers[np.arange(len(x))[:, None] % 2, x]
        base, cl = f.write(plan, frame, x, cmd, rng)
        clips += cl
        samples, dt = f.capture(plan, base, rng, 0.03, 3)
        sig, where, strength = f.align(samples, frame, pitch)
        low = min(low, strength.min())
        true = dt[:, :, frame.anchors * 4 + (len(f.MARK) - 1) * 2]
        slips += int(np.sum(abs(where - true) > 2))
        if j < 0:
            signals.append(sig)
            pilots.append(x)
        else:
            if j == 0:
                decoder = Joint(signals, pilots, size)
            soft, old, new, _ = decoder.read(sig)
            if j == 0:
                assert np.allclose(
                    soft, decoder.rx.margins(sig, decoder.model), rtol=1e-12, atol=1e-12
                )
            answers.append((old, new))
            if (j + 1) % 30 == 0:
                print("mid", mid, "strips", j + 1, flush=True)
    reports = []
    for which, kind in enumerate(("baseline", "joint")):
        recv = [[None] * N for _ in range(LANES)]
        wrong = 0
        for j, trial in enumerate(answers):
            for lane, out in enumerate(trial[which]):
                if out is None:
                    continue
                ident = plan.j * 1000000 + j * LANES + lane
                wrong += int(out != ident.to_bytes(4, "big") + tx[lane][j])
                if int.from_bytes(out[:4], "big") == ident:
                    recv[lane][j] = out[4:]
        losses = [row.count(None) for row in recv]
        got = restore(recv, size - 4)
        ok = sum(a == b for a, b in zip(got, truth, strict=True))
        silent = sum(a is not None and a != b for a, b in zip(got, truth, strict=True))
        missing = " ".join(
            f"{lane}/{j}"
            for lane, row in enumerate(recv)
            for j, u in enumerate(row)
            if u is None
        )
        reports.append(
            dict(
                reader=kind,
                mid=mid,
                layer=plan.j,
                seed=seed,
                pitch=pitch,
                user=size - 4,
                protected_gb=frame.gb(plan, extra) * K / N,
                packets=N * LANES,
                missing=sum(losses),
                max_in_lane=max(losses),
                wrong=wrong,
                ok_lanes=ok,
                silent=silent,
                correct_group_bytes=ok * K * (size - 4),
                low=low,
                slips=slips,
                clips=clips,
                erased=missing,
            )
        )
    return reports


if __name__ == "__main__":
    start = time.monotonic()
    with (
        get_context("spawn").Pool(2) as pool,
        (HERE / "protected.csv").open("w") as out,
    ):
        for i, reports in enumerate(pool.imap(evaluate, [140, 141, 152, 255])):
            if not i:
                w = csv.DictWriter(out, fieldnames=reports[0])
                w.writeheader()
            w.writerows(reports)
            out.flush()
            print(
                reports[0]["mid"],
                [(r["missing"], r["ok_lanes"]) for r in reports],
                round(time.monotonic() - start, 1),
                flush=True,
            )

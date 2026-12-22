"""Two simulated regions per coating. Test causal reuse of reader calibration."""

import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

import balance_codec as codec
import balance_study as study

REGION = 48
STEP = 8
RAMPS = (0.0, 0.04, -0.04)


def replay(d, rx, signals, refresh):
    """Only the initial reader and received signals are available here."""
    answers, refits, batch = [], [], []
    for i, signal in enumerate(signals, 1):
        z = study.estimate(d, rx, signal)
        answer, _ = codec.read(z)
        answers.append(answer)
        if refresh and answer is not None:
            # Reconstruct the full pattern, including parity, from accepted bytes.
            batch.append((signal, codec.write(answer)))
        if refresh and i % STEP == 0 and i < len(signals):
            if batch:
                rx = study.train(d, records=batch)
            refits.append(len(batch))  # Zero means keep the last reader.
            batch = []
    return answers, refits


def score(answers, payloads):
    rows = []
    for start in (0, REGION):
        end = start + REGION
        pairs = list(zip(answers[start:end], payloads[start:end], strict=True))
        assert len(pairs) == REGION
        rows.append(
            dict(
                exact=sum(a == p for a, p in pairs),
                rejected=sum(a is None for a, _ in pairs),
                wrong_accepted=sum(a is not None and a != p for a, p in pairs),
            )
        )
    return rows


def run(job):
    m, drift, seed = job
    d = replace(
        study.adjust(study.design(180, m["layer"]), 64, False),
        pitch=160,
        noise=0.01,
        speed=7.69,
        read_speed=7.69,
    )
    gains = np.linspace(0.0, drift, 2 * REGION)
    rng = np.random.default_rng([seed, 214])
    payloads = [rng.bytes(codec.B) for _ in gains]
    states = [codec.write(p) for p in payloads]

    def traces(powers, start):
        data = []
        for i in range(start, len(gains)):
            s = study.expose(d, m, powers, states[i], seed + 2 + i, gains[i])
            s.setflags(write=False)
            data.append(s)
        return tuple(data)

    p, rx = study.calibrate(d, m, seed)
    signals = traces(p, 0)
    frozen, _ = replay(d, rx, signals, False)
    updated, refits = replay(d, rx, signals, True)
    assert frozen[:STEP] == updated[:STEP]

    # Repeating the ladder actually changes the second region's written marks.
    # Only the simulator sees the gain when generating these calibration traces.
    current = dict(m, gain=m["gain"] * (1.0 + gains[REGION]))
    p2, rx2 = study.calibrate(d, current, seed + 200)
    new_region, _ = replay(d, rx2, traces(p2, REGION), False)
    standard = frozen[:REGION] + new_region
    return dict(
        layer=m["layer"],
        model=m["id"],
        seed=seed,
        final_gain_change=drift,
        standard=score(standard, payloads),
        frozen=score(frozen, payloads),
        refreshed=score(updated, payloads),
        accepted_frames_per_refit=refits,
    )


def main():
    jobs = [
        (model, drift, 93_000_000 + 10_000 * i + 1000 * model["layer"])
        for i, drift in enumerate(RAMPS)
        for model in study.closest()
    ]
    with mp.get_context("spawn").Pool(4) as pool:
        runs = pool.map(run, jobs)
    totals = []
    for drift in RAMPS:
        group = [r for r in runs if r["final_gain_change"] == drift]
        for reader in ("standard", "frozen", "refreshed"):
            for idx in (0, 1):
                row = dict(
                    final_gain_change=drift,
                    reader=reader,
                    region=idx + 1,
                    frames=REGION * len(group),
                )
                for metric in ("exact", "rejected", "wrong_accepted"):
                    row[metric] = sum(r[reader][idx][metric] for r in group)
                print(row)
                totals.append(row)
    result = dict(
        scope="Simulation only. One model per layer, two consecutive regions per run.",
        pitch_nm=160,
        pulse_power_rms_fraction=0.01,
        gain="Linear fractional gain change from zero to the stated endpoint.",
        bytes_per_frame=codec.B,
        frames_per_region=REGION,
        standard="Ladder and known patch at each region start. Same payloads and "
        "seeds, separately written second region with newly calibrated powers.",
        frozen="One initial ladder and known patch. Same traces as refreshed.",
        refreshed="Same initial pair. Refit for the next batch using only accepted "
        "decoded frames in the last batch. Keep reader if none pass.",
        refresh_interval=STEP,
        totals=totals,
        runs=runs,
    )
    study.OUT.mkdir(exist_ok=True)
    (study.OUT / "reuse.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

from trial import evaluate
from framed import OUT, DEV, MAP
from multiprocessing import get_context
import time, sys, csv, os


def jobs(name):
    if name == "screen":
        for mid in DEV + [53, 0]:
            for p in ["dense", "stress"]:
                for k in ["probe", "soft", "fixed", "tuned"]:
                    yield dict(
                        mid=mid,
                        profile=p,
                        kind=k,
                        n=3,
                        seed=630000 + mid,
                        controls=k == "soft",
                    )
    elif name == "whole":
        for mid in MAP:
            for i, profile in enumerate(["dense", "stress"]):
                yield dict(
                    mid=mid,
                    profile=profile,
                    kind="soft",
                    n=3,
                    seed=690000 + mid + 1000 * i,
                    controls=False,
                )
    elif name == "limits":
        for mid in DEV:
            for i, profile in enumerate(["dense", "stress"]):
                for kw in [
                    dict(),
                    dict(radial=10.0),
                    dict(radial=25.0),
                    dict(bow=0.1),
                    dict(span=2),
                    dict(span=3),
                    dict(height=2),
                ]:
                    yield dict(
                        mid=mid,
                        profile=profile,
                        kind="soft",
                        n=3,
                        seed=710000 + mid + 1000 * i,
                        controls=not kw,
                        **kw,
                    )
    elif name == "fine":
        for mid in DEV:
            for i, profile in enumerate(["dense", "stress"]):
                yield dict(
                    mid=mid,
                    profile=profile,
                    kind="soft",
                    n=10,
                    seed=740000 + mid + 1000 * i,
                    fine=True,
                    controls=False,
                )
    elif name == "side":
        for mid in DEV:
            for i, profile in enumerate(["dense", "stress"]):
                for radial in [0.0, 10.0, -10.0, 25.0, -25.0]:
                    yield dict(
                        mid=mid,
                        profile=profile,
                        kind="soft",
                        n=3,
                        seed=710000 + mid + 1000 * i,
                        radial=radial,
                        controls=False,
                        side=True,
                    )
    elif name == "combine":
        for mid in DEV:
            for i, profile in enumerate(["buffered", "stress"]):
                for radial in [-25.0, 25.0]:
                    yield dict(
                        mid=mid,
                        profile=profile,
                        kind="soft",
                        n=3,
                        seed=910000 + mid + 1000 * i,
                        span=1 if i == 0 else 3,
                        radial=radial,
                        side=True,
                        controls=False,
                    )
    elif name == "long":
        # Four worst responses by pre-correction BER for each layout, one per layer.
        with (OUT / "whole.csv").open() as src:
            rows = list(csv.DictReader(src))
        assert len(rows) == 514
        for layer in range(4):
            for i, profile in enumerate(["dense", "stress"]):
                cases = [
                    r
                    for r in rows
                    if r["layer"] == str(layer) and r["profile"] == profile
                ]
                mid = int(max(cases, key=lambda a: float(a["ber"]))["mid"])
                yield dict(
                    mid=mid,
                    profile=profile,
                    kind="soft",
                    n=120,
                    seed=810500 + mid + 1000 * i,
                    controls=False,
                )
    elif name == "confirm":
        for job in jobs("fine"):
            if job["profile"] == "dense":
                yield {**job, "profile": "buffered"}
                if job["mid"] == 150:
                    yield {**job, "fine": False}
            else:
                yield {**job, "span": 3}
        for job in jobs("long"):
            if job["profile"] == "dense":
                yield {**job, "profile": "buffered"}
    elif name == "extended":
        for job in jobs("long"):
            if job["profile"] == "stress":
                yield {**job, "span": 3}
    elif name == "match":
        # Same 24 alternative responses as stretch. 45 user packets per response in each.
        for job in jobs("stretch"):
            yield {
                **job,
                "profile": "buffered",
                "seed": 860000 + job["mid"],
                "n": 15,
                "span": 1,
            }
    elif name == "stretch":
        import numpy as np

        for j in range(4):
            options = sorted(
                (m for m in MAP.values() if m["layer"] == j and m["id"] not in DEV),
                key=lambda m: m["score"],
            )
            for k in np.linspace(0, len(options) - 1, 6).round().astype(int):
                mid = options[k]["id"]
                yield dict(
                    mid=mid,
                    profile="stress",
                    kind="soft",
                    n=5,
                    seed=850000 + mid,
                    span=3,
                    controls=False,
                )
    else:
        raise ValueError(name)


def run(task):
    return evaluate(**task)


def sweep(name, workers):
    tasks = list(jobs(name))
    t0 = time.time()
    with (
        get_context("spawn").Pool(workers) as pool,
        (OUT / (name + ".csv")).open("w") as f,
    ):
        for i, rows in enumerate(pool.imap(run, tasks)):
            if i == 0:
                dw = csv.DictWriter(f, fieldnames=list(rows[0]))
                dw.writeheader()
            dw.writerows(rows)
            f.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                print(i + 1, len(tasks), round(time.time() - t0, 2), flush=True)


if __name__ == "__main__":
    sweep(sys.argv[1], int(os.getenv("WORKERS", "5")))

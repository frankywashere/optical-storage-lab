"""Decode four five-pulse layers from averaged views. Retain soft evidence and skip a redundant fit."""

from pathlib import Path
import sys, time, os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "region_next"))
sys.path.insert(0, str(ROOT / "synth_next"))
from area_rx import g, fit, np, P, get_context, save_result, slot, outcome
from revise import decisions, savepack, observe, fast_decode, clues
from sensor import Sensor
from rowfix import refine as baseline

W = (688, 676, 688, 688)


def refine(params, packed):
    if packed:
        sys.path.insert(0, str(ROOT))
        from kernel_next.predict import refine as faster

        return faster(params)
    return baseline(params)


def run(args, *, observation=None):
    L, root, tag, mode, version, generate = args
    packed = version != "stock"
    target = root / tag
    target.mkdir(exist_ok=True, parents=True)
    base = HERE / "scratch/views" if generate else HERE / "views"
    base.mkdir(parents=True, exist_ok=True)
    std = ROOT / "region_next" / "recording"
    labels = np.load(std / f"label{L}.npy")

    def read(k, n):
        if observation is not None:
            return observation(k, n)
        filename = f"v{L}_{k}_{n}.npy"
        if (std / filename).exists():
            return np.load(std / filename)
        loc = base / filename
        if not loc.exists():
            assert generate, filename
            print("synthesizing", filename, flush=True)
            sensor = Sensor("full", 5, L)
            v = sensor.read(k, n)
            assert sensor.slips == 0
            tmp = loc.with_suffix(".%d.npy" % os.getpid())
            np.save(tmp, v)
            tmp.replace(loc)
        return np.load(loc)

    first = (8, 6, 10, 8)[L] if mode == "short" else (10, 6, 10, 10)[L]
    retry = (14, 12, 16, 14)[L] if mode == "short" else (20, 14, 20, 20)[L]
    policy = [(first, 18), (retry, 22), (32, 26)]
    if mode in ("staged", "steady"):
        first = ((8, 6, 10, 8) if mode == "staged" else (10, 6, 12, 10))[L]
        policy = [
            (first, 14 if first == 8 else 18),
            (first + 2, 20),
            (first + 6, 22),
            (30, 26),
        ]
    got = [[None] * 9 for _ in range(360)]
    slots = [[slot("full", j, i) for i in range(9)] for j in range(360)]
    levels = [0] * 180
    ledger = []
    history = []
    start = time.perf_counter()

    def state(passes, step):
        groups = decisions("full", got)
        missing = [row.count(None) for row in groups]
        history.append(
            dict(
                layer=L,
                passes=passes,
                phase=step,
                missing=sum(missing),
                worst=max(missing),
                groups=sum(x <= 3 for x in missing),
                elapsed_s=round(time.perf_counter() - start, 4),
            )
        )
        print("state", history[-1], flush=True)
        return missing

    for stage, (passes, rounds) in enumerate(policy):
        losses = [row.count(None) for row in decisions("full", got)]
        if max(losses) <= 3:
            break

        def needed(j):
            return any(
                p is None and losses[slots[j][i][0]] > 3 for i, p in enumerate(got[j])
            )

        pairs = sorted({j // 2 for j in range(360) if needed(j)})
        print("starting", L, passes, len(pairs), flush=True)
        d, model, predict = refine(
            fit(L, [read(k, passes) for k in range(-5, 0)], labels), packed
        )
        print("native", L, passes, getattr(predict, "native_used", False), flush=True)
        soft = np.zeros((360, 9, W[L] * 8))
        cache = {}
        use_gpu = version == "metal" and stage == 0
        if use_gpu:
            import metal_batch as hybrid

            hybrid.setup(d)
        size = 16 if use_gpu else 1
        device_s = check_s = 0.0
        for offset in range(0, len(pairs), size):
            batch = []
            part = pairs[offset : offset + size]
            for k in part:
                v = g.retime(read(k, passes), P)
                for side in (0, 1):
                    j = 2 * k + side
                    if None not in got[j]:
                        continue
                    batch.append(
                        (
                            j,
                            *observe(
                                d, model, v if not side else np.roll(v, 12, axis=1)
                            ),
                        )
                    )
            if use_gpu:
                outputs, steps, device, checks = hybrid.process(
                    d, predict, batch, rounds, soft
                )
                device_s += device
                check_s += checks
            else:
                outputs, steps = zip(
                    *(
                        fast_decode(
                            d, j, err, raw, rounds, predict, got[j], capture=soft[j]
                        )
                        for j, h, err, raw in batch
                    )
                )
            for (j, h, err, raw), result, n in zip(batch, outputs, steps, strict=True):
                prev = got[j]
                assert all(
                    (a is None or a == b)
                    and (
                        b is None
                        or (
                            len(b) == d.size
                            and int.from_bytes(b[:4], "big") == 1000000 * L + 9 * j + i
                        )
                    )
                    for i, (a, b) in enumerate(zip(prev, result, strict=True))
                )
                got[j] = result
                if None in result:
                    cache[j] = (err, raw)
                ledger.append(
                    dict(
                        j=j,
                        passes=passes,
                        extra=passes - levels[j // 2],
                        shift=h,
                        rounds=n,
                        prior=9 - prev.count(None),
                        left=result.count(None),
                    )
                )
            for k in part:
                levels[k] = passes
            if (offset + len(part)) % (48 if use_gpu else 60) == 0:
                print(
                    "read",
                    L,
                    passes,
                    offset + len(part),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        if use_gpu:
            print("GPU time and check time", L, device_s, check_s, flush=True)
        savepack(target / f"before{L}_{passes}.bin", got, L)
        losses = state(passes, 0)
        # Keep the first decoder's bit confidence. No second fitting or image processing.
        previous_loss = sum(losses)
        adaptive = mode in ("steady", "staged")
        for boost in (4, 7, 11):
            if adaptive and (
                sum(losses) > 430 or (boost > 4 and previous_loss - sum(losses) < 10)
            ):
                break
            previous_loss = sum(losses)
            if max(losses) <= 3:
                break
            groups = decisions("full", got)
            data = np.zeros((18, 180, W[L] * 8))
            for j in cache:
                for i, (a, b) in enumerate(slots[j]):
                    data[a, b] = soft[j, i]
            proposed = {
                a: clues.propose(group, data[a]) * boost
                for a, group in enumerate(groups)
                if losses[a] > 3
            }
            for j, (err, raw) in cache.items():
                if not needed(j):
                    continue
                hint = np.zeros_like(soft[j])
                for i, (a, b) in enumerate(slots[j]):
                    if a in proposed:
                        hint[i] = proposed[a][b]
                got[j], _ = fast_decode(d, j, err, raw, 12, predict, got[j], hint=hint)
            losses = state(passes, boost)
        savepack(target / f"after{L}_{passes}.bin", got, L)
        del cache, soft
    save_result("full", L, got, target, ledger, history)
    assert None not in outcome("full", L, got)
    return (target / f"recovered{L}.bin").read_bytes()


if __name__ == "__main__":
    mode, version, action, name, *layers = sys.argv[1:]
    assert (
        mode in ("short", "original", "staged", "steady")
        and version in ("packed", "stock", "metal")
        and action in ("generate", "replay")
    )
    layers = list(map(int, layers)) or [0, 1, 2, 3]
    root = HERE / "scratch" if action == "generate" else HERE
    name = Path(name)
    t = time.perf_counter()
    args = [(i, root, name, mode, version, action == "generate") for i in layers]
    with get_context("spawn").Pool(
        2 if action == "generate" and mode != "steady" else len(layers)
    ) as pool:
        results = pool.map(run, args)
    if layers == [0, 1, 2, 3]:
        (root / name / "recovered.bin").write_bytes(b"".join(results))
    print("elapsed", time.perf_counter() - t, flush=True)

"""Compare the CPU decoder with a tiled implementation using Metal for the LDPC rows."""

from metal_api import (
    fs,
    np,
    HERE,
    AREA,
    gpu,
    prepare,
    frames,
    L,
    dim,
    bits,
    edge,
    hdr,
    known,
    time,
    write_csv,
    position,
    expected,
    csv,
)


def tile(d, predict, obs, check=gpu, rounds=16, capture=None):
    # Same row/shade decisions as fast_strip.decode, advancing multiple strips
    # together. Only independent packets in flight are sent to the check kernel.
    order = fs.mix(3)
    k = len(obs)
    out = [[None] * 9 for _ in obs]
    messages = np.zeros((k, 9, len(edge)))
    ext = np.zeros((k, 9, bits))
    optical = np.empty_like(ext)
    current = [raw for j, _, err, raw in obs]
    headers = [hdr(j) for j, _, err, raw in obs]
    active = np.ones((k, 9), bool)
    written = {}
    steps = np.zeros(k, int)
    device_time = 0
    check_time = 0
    for it in range(rounds + 1):
        strips = np.flatnonzero(active.any(axis=1))
        if not len(strips):
            break
        for s in strips:
            fs.margins(current[s], d.ids, order, optical[s])
            optical[s][:, known] = headers[s]
            steps[s] = it
        t = time.perf_counter()
        ii, jj = np.nonzero(active)
        post = optical[active] + ext[active]
        msg = messages[active]
        done, gputime = check(post, msg, 3 if it < rounds else 26)
        if capture is not None:
            capture[active] = post[:,96:(dim+8)*8]
        device_time += gputime
        messages[active] = msg
        ext[active] = post - optical[active]
        check_time += time.perf_counter() - t
        for i in np.flatnonzero(done):
            s, lane = ii[i], jj[i]
            j = obs[s][0]
            u = fs.packet(post[i], dim, 1000000 * L + 9 * j + lane)
            if u is not None:
                out[s][lane] = u
                active[s, lane] = False
        if it == rounds:
            break
        for s in strips:
            if not active[s].any():
                continue
            j, _, err, raw = obs[s]
            joint = current[s].copy()
            for i, u in enumerate(out[s]):
                if u is None:
                    t = np.clip(0.9 * ext[s, i], -9.0, 9.0)
                    t[known] = optical[s, i, known]
                    fs.transfer(joint, d.ids[i], order, t)
                else:
                    if (s, i) not in written:
                        written[s, i] = fs.encoded(u, 3)[0].ravel()
                    joint[d.ids[i]] = -1000.0
                    joint[d.ids[i], written[s, i]] = 0.0
            fs.normalize(joint)
            v = raw + predict(joint, err)
            current[s] = v if it == 0 else 0.65 * v + 0.35 * current[s]
    return out, steps, device_time, check_time


def baseline(d, predict, obs):
    seen = [
        fs.decode(d, j, err, raw, 16, predict, [None] * 9) for j, _, err, raw in obs
    ]
    out, steps = zip(*seen)
    return out, steps, 0, 0


def main():
    name = prepare()
    d, predict, obs = frames()
    # Warm the relevant Numba and GPU kernels. Alternate order across trials.
    baseline(d, predict, obs[:1])
    tile(d, predict, obs[:1])
    rows = []
    trials = []
    records = {}
    for rep in range(2):
        for fn in [tile, baseline] if rep == 0 else [baseline, tile]:
            start = time.perf_counter()
            out, n, dev, checks = fn(d, predict, obs)
            wall = time.perf_counter() - start
            timing = dict(
                device=name,
                version=fn.__name__,
                repeat=rep,
                seconds=wall,
                kernel_s=dev,
                check_path_s=checks,
                accepted=sum(9 - a.count(None) for a in out),
            )
            print(timing, flush=True)
            trials.append(timing)
            if rep:
                assert all(a == b for a, b in zip(out, records[fn][0], strict=True))
            else:
                records[fn] = out, n
    # Scoring happens only once all decoding is complete.
    _, truth = expected(L, 18)
    with (AREA / "fast/trials2.csv").open() as fp:
        old = {int(r["j"]): r for r in csv.DictReader(fp) if int(r["reads"]) == 10}
    for s, (j, _, _, _) in enumerate(obs):
        row = dict(strip=j)
        for fn in (baseline, tile):
            decoded, steps = records[fn]
            x = decoded[s]
            for i, u in enumerate(x):
                if u is not None:
                    a, b = position(j, i, 18)
                    assert (
                        u == (L * 1000000 + j * 9 + i).to_bytes(4, "big") + truth[a][b]
                    )
            gaps = "".join(str(i) for i in range(9) if x[i] is None) or "-"
            if fn == baseline:
                assert old[j]["gaps"] == gaps and int(old[j]["iterations"]) == steps[s]
            row[fn.__name__ + "_gaps"] = gaps
            row[fn.__name__ + "_round"] = steps[s]
        rows.append(row)
    print(
        "Changed",
        sum(r["baseline_gaps"] != r["tile_gaps"] for r in rows),
        "strip masks",
    )
    write_csv("packets.csv", rows)
    write_csv("timings.csv", trials)
    for fn in (baseline, tile):
        u = records[fn][0]
        (HERE / (fn.__name__ + ".bin")).write_bytes(
            b"".join(a if a is not None else bytes(dim) for row in u for a in row)
        )


if __name__ == "__main__":
    main()

"""Share outer parity across four simulated layer regions, with explicit addresses."""

from dataclasses import replace, asdict
from struct import pack, unpack
import json
import multiprocessing as mp
import sys
from zlib import crc32
import numpy as np
import slow_outer as outer
from slow_read import (
    codec,
    config,
    settings,
    scans,
    burned,
    decode,
    change,
    metric,
    OUT,
    SLOW,
)
from drive_write import Design
from calib_files import getdata
from slow_region import LOOKS

TOTAL = 192
PARITY = 16
WIDTH = codec.B - 8
PAYLOAD = WIDTH * (TOTAL - PARITY) - 8
CODES = dict(total=TOTAL, width=WIDTH, parity=PARITY)
GROUPS = ((169, 185, 270, 60), (275, 185, 270, 60), (157, 209, 234, 28))


def encode(file, group):
    if len(file) > PAYLOAD:
        raise ValueError("payload too long")
    buf = pack(">II", len(file), crc32(file)) + file.ljust(PAYLOAD, b"\0")
    rows = outer.encode(
        [buf[i : i + WIDTH] for i in range(0, len(buf), WIDTH)], **CODES
    )
    return [pack(">II", group, i) + row for i, row in enumerate(rows)]


def recover(parts):
    rows = [None] * TOTAL
    group = None
    for part in parts:
        if part is None:
            continue
        if len(part) != codec.B:
            return None
        gid, idx = unpack(">II", part[:8])
        if group is None:
            group = gid
        if gid != group or idx >= TOTAL or rows[idx] is not None:
            return None
        rows[idx] = part[8:]
    fixed = outer.decode(rows, **CODES)
    if fixed is None:
        return None
    buf = b"".join(fixed)
    size, check = unpack(">II", buf[:8])
    file = buf[8 : size + 8]
    if size > PAYLOAD or crc32(file) != check or any(buf[8 + size :]):
        return None
    return group, file


def net(pitch):
    return metric(pitch)["gb"] * PAYLOAD / (TOTAL * codec.B)


def layer(job):
    m, seed, pitch, case, parts, demo = job
    start = seed + m["layer"] * 1000
    d = replace(config(m, pitch, SLOW, 0.02, True, 3.5), read_speed=SLOW)
    powers, rxs, field = settings(d, m, start, 5.0, LOOKS, True)
    output = [[] for _ in LOOKS]
    saved = []
    for i, part in enumerate(parts):
        scenario = (
            ("steady", "plus", "minus", "skew")[i % 4] if case == "mixed" else case
        )
        mask = burned(
            d,
            field(i + 2),
            powers,
            codec.write(part),
            start + 2 + i,
            change(scenario, i),
        )
        for j, (rx, signal) in enumerate(
            zip(rxs, scans(d, mask, start + 2 + i), strict=True)
        ):
            if demo and j == 3:
                signal = signal.astype("f4")
                saved.append(signal)
            output[j].append(decode(d, rx, signal))
    if demo:
        return output, dict(
            signals=np.stack(saved), design=json.dumps(asdict(d)), **rxs[-1]
        )
    return output, None


def group_trial(pool, ids, seed, pitch, case, demo=False):
    src = np.random.default_rng([seed, 39]).bytes(PAYLOAD)
    gid = seed + 127
    parts = encode(src, gid)
    mapping = {m["id"]: m for m in getdata()}
    jobs = [
        (mapping[mid], seed, pitch, case, parts[i::4], demo)
        for i, mid in enumerate(ids)
    ]
    received = pool.map(layer, jobs)
    trials = []
    first = [None] * TOTAL
    for j, count in enumerate(LOOKS):
        scan = [received[i % 4][0][j][i // 4] for i in range(TOTAL)]
        first = [b if a is None else a for a, b in zip(first, scan)]
        ans = recover(first)
        raw = recover(scan)
        trials.append(
            dict(
                scans=count,
                rejected=[first[i::4].count(None) for i in range(4)],
                wrong=sum(a is not None and a != b for a, b in zip(first, parts)),
                good=ans == (gid, src),
                wrong_file=ans is not None and ans != (gid, src),
                fixed_rejects=scan.count(None),
                fixed_ok=raw == (gid, src),
            )
        )
    if demo:
        values = {
            str(k) + "_" + key: v
            for k, (_, packets) in enumerate(received)
            for key, v in packets.items()
        }
        np.savez_compressed(OUT / "four_layers.npz", **values)
        (OUT / "original.bin").write_bytes(src)
    print(
        seed,
        pitch,
        ids,
        case,
        [(sum(t["rejected"]), t["good"]) for t in trials],
        trials[-1]["rejected"],
        flush=True,
    )
    return dict(
        models=ids, seed=seed, pitch=pitch, case=case, gb=net(pitch), trials=trials
    )


def replay(path):
    parts = []
    with np.load(path, allow_pickle=False) as f:
        for layer_id in range(4):
            pre = f"{layer_id}_"
            view = {k[len(pre) :]: f[k] for k in f.files if k.startswith(pre)}
            d = Design(**json.loads(str(view["design"])))
            for s in view["signals"]:
                parts.append(decode(d, view, s))
    # Receive marks in layer order. Recover their original positions from headers.
    answer = recover(parts)
    if answer is None:
        raise ValueError("incomplete or corrupt group")
    return answer[1], parts.count(None)


def main(command):
    OUT.mkdir(exist_ok=True)
    if command == "recover":
        data, missing = replay(sys.argv[2])
        with open(sys.argv[3], "xb") as f:
            f.write(data)
        print(f"Recovered {len(data)} bytes, {missing} missing patches")
        return
    with mp.get_context("spawn").Pool(4) as pool:
        if command == "groups":
            rows = [
                group_trial(pool, ids, 110000000 + 10000 * j, pitch, "mixed")
                for pitch in [150, 155, 160]
                for j, ids in enumerate(GROUPS)
            ]
        elif command == "adverse":
            rows = [
                group_trial(pool, GROUPS[1], 111000000, pitch, "skew")
                for pitch in [155, 160, 165, 170]
            ]
        elif command == "demo":
            rows = [group_trial(pool, GROUPS[0], 112000000, 155, "mixed", True)]
        else:
            raise ValueError(command)
    (OUT / f"{command}.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "recover":
        main("recover")
    else:
        for name in sys.argv[1:]:
            main(name)

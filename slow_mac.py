"""Offline Mac-to-controller interface test. Only files and pipes, no drive I/O."""

from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
from struct import Struct
import subprocess
import tempfile
from zlib import crc32
import sys
import numpy as np
from slow_group import encode, recover, GROUPS, PAYLOAD, net
from slow_read import (
    OUT,
    config,
    SLOW,
    codec,
    settings,
    burned,
    change,
    observe,
    train,
    decode,
    electrons,
)
from slow_adc import transfer, retry
from calib_files import getdata

HEADER = Struct(">4sIII")
PATCHES = 49
SAMPLES = codec.N * 4
PASSES = 16
BASE = Path(__file__).resolve().parent


def known(layer):
    return np.random.default_rng([541, layer]).integers(
        0, 8, (codec.NY, codec.NX), dtype="u1"
    )


def parse_command(packet, seq):
    if len(packet) != 781:
        raise ValueError("wrong command size")
    magic, i, count, check = HEADER.unpack_from(packet)
    buf = packet[HEADER.size :]
    if (magic, i, count, check) != (b"SBD1", seq, 765, crc32(buf)):
        raise ValueError("bad controller frame")
    bits = np.unpackbits(np.frombuffer(buf, dtype="u1")).reshape(-1, 3)
    return (bits @ np.array([4, 2, 1], dtype="u1")).reshape(codec.NY, codec.NX)


def reply(raw, seq):
    if len(raw) != SAMPLES:
        raise ValueError("wrong sample count")
    return HEADER.pack(b"SBR1", seq, SAMPLES, crc32(raw)) + raw


def device(d, mask, seed, dc=False):
    # Illuminate the same fixed recording for each look. Sample and quantize
    # each pass before combining it with any other pass.
    rng = np.random.default_rng([seed, 918])
    light = observe(d, mask, None)
    n = electrons(d) / 4
    draws = (PASSES, *light.shape)
    signals = rng.poisson(np.maximum(light * n, 0), size=draws) / n
    signals += rng.normal(0, 0.001, draws)
    h = transfer(4 * d.read_speed * 1e9 / d.pitch, light.shape[-1])
    if dc:
        # Hypothetical pre-AC access. Same low-pass response, full baseline.
        w = np.fft.rfftfreq(light.shape[-1], d.pitch / (4 * d.read_speed * 1e9))
        h = h.copy()
        h[0] = 1
        h[1:] *= (1j * w[1:] + 20000) / (1j * w[1:])
        trace = np.fft.irfft(np.fft.rfft(signals) * h, axis=-1)
        return np.clip(np.floor((trace - 0.25) * 320), 0, 255).astype("u1")
    ac = np.fft.irfft(np.fft.rfft(signals) * h, axis=-1)
    return np.clip(np.floor((ac + 0.25) * 512), 0, 255).astype("u1")


def controller(job):
    m, seed, pitch, packets, speed, width, dc, first = job
    layer = m["layer"]
    d = replace(config(m, pitch, speed, 0.02, True, width), read_speed=speed)
    # The simulated drive has a factory calibration routine for a 21-step
    # power sweep. The Mac never receives the material or any true labels.
    p, _, field = settings(d, m, seed, 5.0, (1,), True)
    frames = []
    for j in range(len(packets) // 781):
        index = first + j
        states = parse_command(packets[j * 781 : (j + 1) * 781], index)
        drift = (
            0
            if j == 0
            else change(("steady", "plus", "minus", "skew")[(j - 1) % 4], j - 1)
        )
        mask = burned(d, field(j + 1), p, states, seed + 1 + j, drift)
        scans = device(d, mask, seed + 1 + j, dc)
        frames.extend(
            reply(s.tobytes(), index * PASSES + k) for k, s in enumerate(scans)
        )
    return b"".join(frames)


def unpack_signal(data, stored=PASSES):
    x = np.frombuffer(data, dtype="u1").reshape(
        4, PATCHES, stored, codec.NY, codec.NX * 4
    )
    return x


def geometry(pitch):
    if np.isscalar(pitch):
        return (pitch,) * 4, (48,) * 4
    if tuple(pitch) != (175, 160, 160, 150):
        raise ValueError("Unknown pitch profile")
    return tuple(pitch), (44, 48, 48, 52)


def capacity(pitch):
    lengths, counts = geometry(pitch)
    # Charge one ladder and one known patch per layer, pad to the longest.
    return net(160) * 8000 / max(p * (k + 2) for p, k in zip(lengths, counts))


def from_samples(data, pitch, speed, looks, dc=False, stored=PASSES):
    if not 1 <= looks <= stored:
        raise ValueError("scan count out of range")
    pitches, counts = geometry(pitch)
    flat = unpack_signal(data, stored).reshape(-1, stored, codec.NY, codec.NX * 4)
    readings = np.split(flat, np.cumsum(np.array(counts) + 1)[:-1])
    methods = []
    pieces = []
    for layer, region in enumerate(readings):
        # Only public format geometry and received 8-bit samples are available.
        d = replace(
            config(dict(layer=layer), pitches[layer], speed, 0.02, True, 3.5),
            read_speed=speed,
        )
        codes = region[:, :looks].mean(axis=1) + 0.5
        s = codes / 320 + 0.25 if dc else codes / 512 - 0.25
        rx = train(d, records=[(s[0], known(layer))])
        failed, second = 0, 0
        for trace in s[1:]:
            ans = decode(d, rx, trace)
            if ans is None:
                ans = retry(d, rx, trace)
                second += int(ans is not None)
            failed += int(ans is None)
            pieces.append(ans)
        methods.append(dict(rejected=failed, row_retry_success=second))
    return recover(pieces), methods


def drive(exe, pool, source, gid, ids, pitch, speed, widths, seed, dc=False):
    payload = encode(source, gid)
    pitches, counts = geometry(pitch)
    assignments = [
        layer
        for t in range(max(counts) - 4)
        for layer, c in enumerate(counts)
        if t < c - 4
    ] + list(range(4)) * 4
    assert len(assignments) == 192
    out = b"".join(
        known(layer).tobytes()
        + b"".join(
            codec.write(f).tobytes()
            for f, k in zip(payload, assignments, strict=True)
            if k == layer
        )
        for layer in range(4)
    )
    commands = subprocess.run(
        [exe, "pack"], input=out, stdout=subprocess.PIPE, check=True
    ).stdout
    assert len(commands) == 4 * PATCHES * 781
    offsets = np.r_[0, np.cumsum(np.array(counts) + 1)]
    films = {m["id"]: m for m in getdata()}
    jobs = [
        (
            films[mid],
            seed + layer * 1000,
            pitches[layer],
            commands[offsets[layer] * 781 : offsets[layer + 1] * 781],
            speed,
            widths[layer],
            dc,
            int(offsets[layer]),
        )
        for layer, mid in enumerate(ids)
    ]
    frames = b"".join(pool.map(controller, jobs))
    raw = subprocess.run(
        [exe, "receive"], input=frames, stdout=subprocess.PIPE, check=True
    ).stdout
    rows = []
    for looks in (1, 4, 16):
        answer, layers = from_samples(raw, pitch, speed, looks, dc)
        rows.append(
            dict(
                scans=looks,
                correct=answer == (gid, source),
                wrong=answer is not None and answer != (gid, source),
                layers=layers,
            )
        )
        print(
            ids,
            pitch,
            speed,
            looks,
            [t["rejected"] for t in layers],
            rows[-1]["correct"],
            flush=True,
        )
    return dict(
        models=ids,
        dc=dc,
        pitch=pitch,
        speed=speed,
        widths=widths,
        seed=seed,
        gb=capacity(pitch),
        file_bytes=len(source),
        commands=len(commands),
        responses=len(frames),
        samples=len(raw),
        trials=rows,
    ), raw


def experiments(kind):
    if kind == "mac":
        for ids in GROUPS[:2]:
            for speed in (SLOW, 7.69):
                yield ids, 160, speed, (3.5,) * 4, 120000000
    elif kind == "dc":
        for ids in GROUPS[:2]:
            for speed in (SLOW, 7.69):
                yield ids, 160, speed, (3.5,) * 4, 120000000
    elif kind == "wider":
        for pitch in (175, 185, 195):
            yield GROUPS[1], pitch, SLOW, (3.5,) * 4, 121000000
    elif kind == "validation":
        for seed in (122000000, 123000000, 124000000):
            for pitch in (160, 175):
                yield GROUPS[1], pitch, 7.69, (3.5,) * 4, seed
    elif kind == "mixed":
        for seed in (122000000, 123000000, 124000000, 127000000, 128000000, 129000000):
            yield GROUPS[1], (175, 160, 160, 150), 7.69, (3.5,) * 4, seed
    else:
        raise ValueError(kind)


def main(kind):
    OUT.mkdir(exist_ok=True)
    result = []
    with tempfile.TemporaryDirectory() as tmp, mp.get_context("spawn").Pool(4) as pool:
        exe = Path(tmp) / "SlowHost"
        subprocess.run(["swiftc", "-O", BASE / "SlowHost.swift", "-o", exe], check=True)
        for ids, pitch, speed, widths, seed in experiments(kind):
            source = np.random.default_rng([seed, 91]).bytes(PAYLOAD)
            info, raw = drive(
                exe, pool, source, seed, ids, pitch, speed, widths, seed, kind != "mac"
            )
            result.append(info)
            (OUT / (kind + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["mac"]:
        main(name)

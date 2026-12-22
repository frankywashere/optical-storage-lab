"""Held-out test of nominal neighbouring heat, shot noise and soft-decision retries."""

import json
import numpy as np
import packet
from packet import _MUL, _INV, _CHECK, _syndrome
from shape_decoder import Weighted
from shape_channel import OUT, book, find, Run, pc, SYMS, metrics, rows
from mixed_marks import rotate_bits


def erased(bits, locations):
    # Standard RS errors-and-erasures operation. Remove the known locations from
    # the syndrome recurrence, then solve for all corrected values together.
    word = packet._whiten(np.packbits(bits))
    syn = _syndrome(word)
    seq = syn.copy()
    for p in locations:
        seq = seq[1:] ^ _MUL[_CHECK[1, p], seq[:-1]]
    loc = np.zeros(len(seq) + 1, np.uint8)
    loc[0] = 1
    prev = loc.copy()
    degree, shift, scale = 0, 1, 1
    for i in range(len(seq)):
        d = np.bitwise_xor.reduce(
            _MUL[loc[: degree + 1], seq[i - degree : i + 1][::-1]]
        )
        if not d:
            shift += 1
            continue
        old = loc.copy()
        loc[shift:] ^= _MUL[_MUL[d, _INV[scale]], prev[:-shift]]
        if 2 * degree <= i:
            degree, prev, scale, shift = i + 1 - degree, old, d, 1
        else:
            shift += 1
    if 2 * degree > len(seq):
        raise ValueError("beyond RS budget")
    unknown = np.flatnonzero(
        np.bitwise_xor.reduce(_MUL[loc[: degree + 1, None], _CHECK[degree::-1]]) == 0
    )
    pos = np.union1d(locations, unknown)
    k = len(pos)
    if k != degree + len(locations):
        raise ValueError("incorrect locator count")
    a = np.column_stack((_CHECK[:k, pos], syn[:k]))
    for i in range(k):
        a[i] = _MUL[_INV[a[i, i]], a[i]]
        f = a[:, i].copy()
        f[i] = 0
        a ^= _MUL[f[:, None], a[i]]
    word[pos] ^= a[:, -1]
    if _syndrome(word).any():
        raise ValueError("damaged")
    return packet.decode(np.unpackbits(packet._whiten(word)))


def recover(rx, counts, sector="split"):
    sides = {
        j: rx.decode(samples, sector, raw=True) for j, samples in counts.items() if j
    }
    d = rx.decode(counts[0], sector, sides, distance=True)
    pick = d.argmin(1)
    signs = rx.states[pick].astype(np.uint8)
    margins = np.stack(
        [np.abs(d[:, b == 0].min(1) - d[:, b == 1].min(1)) for b in rx.states.T], axis=1
    )
    estimates = rotate_bits(signs, inverse=True).T
    rel = rotate_bits(margins, inverse=True).T
    files = []
    retries = []
    for stream, r in zip(estimates, rel):
        order = np.argsort(r.reshape(-1, 8).min(1))
        for k in [0, 8, 16, 24, 30, 32]:
            try:
                data = erased(stream, order[:k]) if k else packet.decode(stream)
                files.append(data)
                retries.append(k)
                break
            except ValueError:
                pass
        else:
            files.append(None)
            retries.append(-1)
    return files, retries, signs


def get(ticks, bits, gap, kind):
    if type(kind) is str:
        return find(ticks, bits, gap, kind)
    return next(
        t
        for t in json.loads((OUT / "fixed.json").read_text())
        if t["ticks"] == ticks
        and t["gap"] == gap
        and t["bits"] == bits
        and np.isclose(t["power"], kind)
    )


def experiment(
    spec,
    n=20,
    seed=152001,
    noise=pc.Noise(),
    stack=True,
    sector="split",
    res=32,
    order=2,
    record=False,
    runoptions=None,
    **kwargs,
):
    r = get(*spec)
    b = book(r)
    run = Run(order=order, iterations=4, **(runoptions or {}))
    rx = Weighted(b, res=res, memory=True, run=run, **kwargs)
    results = []
    for i in range(seed, seed + n):
        counts, source, encoded = rx.write_read(i, noise, stack)
        received, retries, got = recover(rx, counts, sector)
        if record and i == seed:
            np.savez_compressed(
                OUT / "capture.npz",
                minus=counts[-1].astype(np.uint16),
                centre=counts[0].astype(np.uint16),
                plus=counts[1].astype(np.uint16),
                spec=np.array(spec, dtype="U"),
                res=res,
                order=order,
            )
            (OUT / "original.bin").write_bytes(b"".join(source))
        good = sum(a == d for a, d in zip(source, received))
        results.append(
            dict(
                seed=i,
                errors=int((got != encoded).sum()),
                ok=received == source,
                good=good,
                retries=retries,
            )
        )
    m = metrics(b, results)
    a = rows()[[i for i, _ in b.selections]]
    pos = np.array([x for _, x in b.selections])
    m.update(
        spec=spec,
        hard=sum(
            max(t["retries"]) == min(t["retries"]) == 0 and t["ok"] for t in results
        ),
        min_mark_nm=float(np.min(a[:, 9] - a[:, 8])),
        min_gap_nm=float(b.pitch + np.min(a[:, 8] + pos) - np.max(a[:, 9] + pos)),
        adjusted_GB=m["net_GB"] * SYMS / (SYMS + 64),
        adjusted_MBps=m["net_MBps_single"] * SYMS / (SYMS + 64),
        stack=stack,
        detector=sector,
        noise=noise.__dict__,
        resolution=res,
        order=order,
        run=run.__dict__,
        parameters=kwargs,
    )
    print(
        spec,
        round(m["adjusted_GB"], 1),
        round(100 * m["ber"], 4),
        m["hard"],
        m["recovered"],
        n,
        flush=True,
    )
    return m


def test_group(name, configs, **options):
    out = []
    for spec in configs:
        out.append(experiment(spec, **options))
        (OUT / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    test_group(
        "verify",
        [
            (7, 5, 2, "all"),
            (7, 5, 2, "single"),
            (8, 6, 2, "all"),
            (8, 6, 2, "single"),
            (8, 6, 2, 1.9),
            (6, 5, 2, "single"),
            (7, 6, 2, "single"),
            (7, 6, 2, "all"),
            (8, 7, 2, "all"),
            (6, 5, 1, "single"),
            (5, 5, 1, "all"),
        ],
        n=12,
    )
    test_group(
        "verify_constant",
        [
            (6, 6, 1, 2.1),
            (7, 6, 2, 2.0),
            (6, 5, 2, 2.2),
            (6, 5, 1, 1.85),
            (6, 6, 1, 2.0),
            (5, 5, 1, 2.25),
        ],
        n=12,
    )

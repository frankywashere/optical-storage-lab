"""Use confidence on rejected packets to resolve missing bits using the same 3 repair packets."""

from groups import (
    specs,
    fit,
    retime,
    np,
    slow_outer,
    adjust,
    OUT,
    sys,
    smart,
    translate,
    centres,
    Path,
)
from records import reload_packet
from numba import njit


@njit(cache=True)
def search(A, rhs, obs, depth):
    # For each byte column choose the least certain independent bit positions
    # for the parity equations. Rank candidate completions by their soft cost.
    width, n = obs.shape
    out = np.zeros_like(obs)
    m = len(A)
    for col in range(width):
        y = obs[col]
        mag = np.abs(y)
        order = np.argsort(mag)
        mat = A.copy()
        residual = rhs[col].copy()
        for i in range(n):
            if y[i] < 0:
                residual ^= mat[:, i]
        piv = np.zeros(m, np.int64)
        others = np.zeros(n - m, np.int64)
        r = q = 0
        for j in order:
            sel = -1
            for a in range(r, m):
                if mat[a, j]:
                    sel = a
                    break
            if sel == -1:
                others[q] = j
                q += 1
                continue
            mat[r], mat[sel] = mat[sel].copy(), mat[r].copy()
            residual[r], residual[sel] = residual[sel], residual[r]
            for i in range(m):
                if i != r and mat[i, j]:
                    mat[i] ^= mat[r]
                    residual[i] ^= residual[r]
            piv[r] = j
            r += 1
        assert r == m and q == n - m
        # Try zero, one, or two flips among the least certain free bits.
        best = np.inf
        bestflip = np.zeros(n, np.uint8)
        for u in range(-1, min(q, depth)):
            for v in range(u, min(q, depth) if u >= 0 else 0):
                cost = 0.0
                vec = residual.copy()
                if u >= 0:
                    cost += mag[others[u]]
                    vec ^= mat[:, others[u]]
                if v > u:
                    cost += mag[others[v]]
                    vec ^= mat[:, others[v]]
                for i in range(m):
                    cost += mag[piv[i]] * vec[i]
                if cost < best:
                    best = cost
                    bestflip[:] = 0
                    if u >= 0:
                        bestflip[others[u]] = 1
                    if v > u:
                        bestflip[others[v]] = 1
                    for i in range(m):
                        bestflip[piv[i]] = vec[i]
        for i in range(n):
            out[col, i] = -1 if (y[i] < 0) != (bestflip[i] == 1) else 1
    return out


def propose(decisions, soft, depth=12):
    lost = [i for i, x in enumerate(decisions) if x is None]
    assert len(lost) > 3
    w = soft.shape[-1] // 8
    # GF(256) check equations expressed in bits, big endian within a byte.
    H = np.hstack([slow_outer._matrix(3, 180), np.eye(3, dtype="u1")])
    z = np.frombuffer(b"".join(x or bytes(w) for x in decisions), dtype="u1").reshape(
        180, w
    )
    prod = slow_outer._MUL[H[:, lost, None], np.array([128, 64, 32, 16, 8, 4, 2, 1])]
    A = (
        np.unpackbits(prod[..., None], axis=-1)
        .transpose(0, 3, 1, 2)
        .reshape(24, -1)
        .copy()
    )
    rhs = np.unpackbits(slow_outer._checks(H, z).T.copy(), axis=1)
    y = soft[lost].reshape(len(lost), w, 8).transpose(1, 0, 2).reshape(w, -1).copy()
    signs = search(A, rhs, y, depth)
    assert np.array_equal(((signs < 0).astype("u1") @ A.T) % 2, rhs)
    hints = np.zeros_like(soft)
    hints[lost] = (
        signs.reshape(w, len(lost), 8).transpose(1, 0, 2).reshape(len(lost), -1)
    )
    return hints


def solve(tag, L, folder, verbose=True, received=None):
    p, widths, *_ = specs[tag]
    w = widths[L]
    decisions = reload_packet(folder, L, w) if received is None else list(received)
    original = decisions.count(None)
    if original <= 3:
        return (
            slow_outer.decode(decisions, 3, total=180, width=w),
            decisions,
            [original],
        )
    with np.load(folder / f"optical{L}.npz") as fp:
        s, k = fp["signals"], fp["pilots"]
    pilots = [retime(q, p) for q in s[:5]]
    d = fit(L, w, pilots, k, (10, 40, 28), 1.0e-4)
    predict = adjust.correction(d, pilots, k, radius=4.2)
    soft = np.zeros((180, w * 8))
    signals = {}
    row = d.rx.row
    valid = d.rx.frame.keep.ravel()
    for j, obs in enumerate(s[5:]):
        if None not in decisions[9 * j : 9 * j + 9]:
            continue
        v = retime(obs, p)
        shift = smart.infer(d, v)
        a, b, m, sd = d.model
        moved = translate(v, shift)
        raw = d.initial(moved)[0][:, 0] * sd[row, 0] + m[row, 0]
        new = np.stack(
            [centres(m[r], sd[r], raw[valid & (row == r)]) for r in range(2)]
        )
        d.model = a, b, new, sd
        signals[j] = d.initial(moved)
    history = [original]
    for boost in (0, 4, 7, 11):
        if decisions.count(None) <= 3:
            break
        hints = propose(decisions, soft) * boost if boost else None
        for j, (err, raw) in signals.items():
            sl = slice(9 * j, 9 * j + 9)
            if None not in decisions[sl]:
                continue
            prior = [
                None if x is None else (L * 1000000 + j * 9 + i).to_bytes(4, "big") + x
                for i, x in enumerate(decisions[sl])
            ]
            b, _ = adjust.decode(
                d,
                j,
                err,
                raw,
                rounds=12 if not boost else 20,
                predictor=predict,
                prior=prior,
                hint=None if not boost else hints[sl],
                capture=None if boost else soft[sl],
            )
            decisions[sl] = [None if x is None else x[4:] for x in b]
        history.append(decisions.count(None))
        if verbose:
            print(tag, L, "boost", boost, "missing", history[-1], flush=True)
    return slow_outer.decode(decisions, 3, total=180, width=w), decisions, history


def check(tag, L):
    folder = OUT / tag
    decoded, packets, hist = solve(tag, L, folder)
    ref = (folder / f"file{L}.bin").read_bytes()
    w = specs[tag][1][L]
    expected = slow_outer.encode(
        [ref[i : i + w] for i in range(0, len(ref), w)], 3, total=180, width=w
    )
    assert all(x is None or x == y for x, y in zip(packets, expected, strict=True))
    if decoded is not None:
        assert b"".join(decoded) == ref
    (folder / f"boost{L}.bin").write_bytes(
        b"".join(b"\x00" + bytes(w) if u is None else b"\x01" + u for u in packets)
    )
    (folder / f"clues{L}.txt").write_text(" ".join(map(str, hist)) + "\n")
    print("checked", tag, L, hist, decoded is not None)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2], int(sys.argv[3]))
    else:
        assert sys.argv[1] == "replay"
        tag = sys.argv[2]
        with Path(sys.argv[4]).open("wb") as fp:
            for L in range(4):
                group, _, _ = solve(tag, L, Path(sys.argv[3]))
                assert group is not None
                fp.write(b"".join(group))

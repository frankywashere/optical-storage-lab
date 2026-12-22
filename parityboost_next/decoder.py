"""Exchange soft estimates between an LDPC decoder and the 28-site optical predictor."""

from prep import np, widths, CACHE, HERE, check, csv, sys
from wavelength_trials import precision
from levels import mix, encoded
from numba import njit
import balance_ldpc as ecc
from types import SimpleNamespace
from math import log1p, expm1
from struct import pack
from zlib import crc32


@njit(cache=True)
def phi(x):
    return log1p(2.0 / expm1(max(1.0e-11, min(x, 28.0))))


@njit(cache=True)
def pass_checks(post, begin, edge, iterations, msg, spa=True):
    # Use check-to-bit messages retained across optical updates.
    vals = np.empty(len(edge))
    for _ in range(iterations):
        for c in range(len(begin) - 1):
            low, high = begin[c], begin[c + 1]
            total = 0.0
            smallest = 1e9
            second = 1e9
            arg = -1
            parity = False
            for a in range(low, high):
                i = edge[a]
                u = post[i] - msg[a]
                post[i] = u
                parity ^= u < 0
                mag = abs(u)
                if spa:
                    vals[a] = phi(mag)
                    total += vals[a]
                elif mag < smallest:
                    second = smallest
                    smallest = mag
                    arg = a
                elif mag < second:
                    second = mag
            for a in range(low, high):
                i = edge[a]
                mag = (
                    phi(total - vals[a])
                    if spa
                    else min(25.0, 0.8 * (second if arg == a else smallest))
                )
                msg[a] = -mag if parity ^ (post[i] < 0) else mag
                post[i] += msg[a]
        if ecc._valid(post, begin, edge):
            return True
    return False


@njit(cache=True)
def project(prob, err, exp, nb, vari):
    n = err.shape[0]
    observations = np.zeros((n + 1, 4))
    out = np.empty_like(err)
    for i in range(n):
        v = m = s = w = 0.0
        for k in range(8):
            p = prob[i, k]
            v += p * err[i, k]
            w += p * err[i, k] ** 2
            m += p * (k - 3.5) / 2.3
            s += p * ((k - 3.5) ** 2 - 5.25) / 4.58
        observations[i, 0] = v
        observations[i, 1] = m
        observations[i, 2] = s
        observations[i, 3] = w - v * v
    for i in range(n):
        pred = 0.0
        var = 1.0 - vari[i]
        for l in range(nb.shape[1]):
            j = nb[i, l]
            if j == -1:
                continue
            for k in range(3):
                pred += exp[i, l, k] * observations[j, k]
            var += exp[i, l, 0] ** 2 * observations[j, 3]
        var = max(0.22, min(1.1, var))
        for k in range(8):
            out[i, k] = 0.5 * (err[i, k] ** 2 - (err[i, k] - pred) ** 2 / var)
    return out


def packet(post, size, address):
    buf = np.packbits(post[: (size + 8) * 8] < 0).tobytes()
    if buf[:12] != pack(">III", size, crc32(buf[:4] + buf[8:]), address):
        return None
    return buf[8:]


def decode(
    d,
    j,
    err,
    raw,
    rounds=20,
    checks=3,
    scale=1.0,
    weight=0.9,
    spa=True,
    prior=None,
    predictor=None,
    hint=None,
    capture=None,
):
    k = (d.size + 8) * 8
    begin, edge = ecc._graph(k, 6120)
    order = mix(3)
    ll = raw
    addr = d.layer * 1000000 + j * 9
    out = [None] * 9 if prior is None else list(prior)
    hdr = np.array(
        [
            np.unpackbits(np.frombuffer(pack(">II", d.size, addr + i), dtype="u1"))
            for i in range(9)
        ]
    )
    known = np.r_[0:32, 64:96]
    messages = np.zeros((9, len(edge)))
    ext = np.zeros((9, 6120))
    optical = np.empty_like(ext)
    peaks = []
    for t in range(rounds + 1):
        optical[:, order] = precision.margins(ll)[d.ids].reshape(9, -1) * scale
        optical[:, known] = 32.0 * (1.0 - 2.0 * hdr)
        joint = ll.copy()
        for i in range(9):
            if out[i] is None:
                if hint is not None:
                    optical[i, 96:k] += hint[i]
                post = optical[i] + ext[i]
                good = pass_checks(
                    post, begin, edge, checks if t < rounds else 26, messages[i], spa
                )
                if capture is not None:
                    capture[i] = post[96:k]
                if good:
                    out[i] = packet(post, d.size, addr + i)
                ext[i] = post - optical[i]
                if out[i] is None:
                    transfer = np.clip(weight * ext[i], -9.0, 9.0)
                    if hint is not None:
                        transfer[96:k] += hint[i]
                    transfer[known] = optical[i, known]
                    joint[d.ids[i]] -= np.einsum(
                        "ij,kj->ik", transfer[order].reshape(-1, 3), precision.lab
                    )
            if out[i] is not None:
                joint[d.ids[i]] = -1000.0
                joint[d.ids[i], encoded(out[i], 3)[0].ravel()] = 0.0
        peaks.append(9 - out.count(None))
        if out.count(None) == 0 or t == rounds:
            break
        prob = precision.posterior(joint)
        prob /= prob.sum(axis=1, keepdims=True)
        update = raw + (
            project(prob, err, d.expanded, d.prec_nb, d.vari)
            if predictor is None
            else predictor(prob, err)
        )
        ll = update if t == 0 else 0.65 * update + 0.35 * ll
    return out, peaks


def model(layer):
    with np.load(CACHE / f"model{layer}.npz") as src:
        return SimpleNamespace(
            layer=layer, size=widths[layer] + 4, **{k: src[k] for k in src.files}
        )


def run(name):
    methods = {
        "sum": {},
        "min": {"spa": False},
        "low": {"scale": 0.85},
        "high": {"scale": 1.15},
        "soft": {"weight": 0.65},
        "long": {"rounds": 45, "checks": 4},
    }
    reports = []
    with (HERE / f"{name}.csv").open("w") as fp:
        for layer in range(4):
            d = model(layer)
            for j in range(4):
                with np.load(CACHE / f"obs{layer}_{j}.npz") as s:
                    err, raw, shift = s["err"], s["raw"], int(s["shift"])
                out, peaks = decode(d, j, err, raw, **methods[name])
                check(layer, j, out)
                row = dict(
                    method=name,
                    layer=layer,
                    strip=j,
                    shift=shift,
                    correct=peaks[-1],
                    wrong=0,
                    miss="".join(str(i) for i, p in enumerate(out) if p is None) or "-",
                    history=" ".join(map(str, peaks)),
                )
                if not reports:
                    w = csv.DictWriter(fp, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                fp.flush()
                print(layer, j, row["correct"], row["miss"], len(peaks) - 1, flush=True)
                reports.append(row)
    print(name, sum(r["correct"] for r in reports), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

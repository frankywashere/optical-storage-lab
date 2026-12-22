"""Run paired LDPC trials on saved five-pulse scans from layer two."""

from pathlib import Path
import ctypes as ct, csv, sys, time, os, subprocess
from struct import pack
from statistics import median
import numpy as np

HERE = Path(__file__).resolve().parent
SCR = HERE / "scratch"
SCR.mkdir(exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(SCR)
AREA = HERE.parent / "region_next"
sys.path.insert(0, str(AREA))
from audit import expected as expected, position as position
from area_rx import fit, g, P
from rowfix import refine
import fast_strip as fs

L = 2
dim = 692
bits = 6120
begin, edge = fs.ecc._graph((dim + 8) * 8, bits)
known = np.r_[0:32, 64:96]


def prepare():
    global lib
    so = SCR / "bridge.dylib"
    subprocess.run(
        [
            "clang",
            "-O3",
            "-fobjc-arc",
            "-dynamiclib",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            str(HERE / "bridge.m"),
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ct.CDLL(str(so))
    lib.prepare.argtypes = (ct.c_char_p, ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_uint)
    lib.prepare.restype = ct.c_char_p
    lib.process.argtypes = (ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p, ct.c_void_p)
    lib.process.restype = ct.c_double
    assert np.diff(begin).min() >= 32 and np.diff(begin).max() <= 64
    assert all(len(set(edge[a:b])) == b - a for a, b in zip(begin, begin[1:]))
    name = lib.prepare(
        (HERE / "layered.metal").read_bytes(),
        begin.ctypes.data,
        edge.ctypes.data,
        len(begin) - 1,
        512,
    )
    assert name, "Metal device or pipeline unavailable"
    return name.decode()


def gpu(post, msg, n):
    x = np.ascontiguousarray(post, dtype=np.float32)
    y = np.ascontiguousarray(msg, dtype=np.float32)
    assert x.shape == (len(y), bits) and y.shape == (len(x), len(edge))
    flags = np.empty(len(x), np.uint32)
    elapsed = lib.process(len(x), n, x.ctypes.data, y.ctypes.data, flags.ctypes.data)
    assert elapsed >= 0
    post[:] = x
    msg[:] = y
    return flags.astype(bool), elapsed


def cpu(post, msg, n):
    return np.array(
        [fs.checks(a, begin, edge, n, b, fs.PHI) for a, b in zip(post, msg)]
    ), 0.0


def hdr(j):
    values = b"".join(pack(">II", dim, L * 1000000 + j * 9 + i) for i in range(9))
    return 32.0 * (
        1.0 - 2.0 * np.unpackbits(np.frombuffer(values, dtype="u1")).reshape(9, 64)
    )


def frames():
    def fetch(j):
        return np.load(AREA / f"recording/v2_{j}_10.npy")

    d, model, predict = refine(
        fit(L, [fetch(i) for i in range(-5, 0)], np.load(AREA / "recording/label2.npy"))
    )
    obs = []
    assert d.size == dim and d.layer == L
    for j in np.linspace(0, 359, 32, dtype=int):
        v = g.retime(fetch(j // 2), P)
        if j % 2:
            v = np.roll(v, 12, axis=1)
        _, err, raw = fs.observe(d, model, v)
        y = np.empty((9, bits))
        fs.margins(raw, d.ids, fs.mix(3), y)
        y[:, known] = hdr(j)
        obs.append((int(j), y, err, raw))
    return d, predict, obs


def write_csv(name, rows):
    with (HERE / name).open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def test(batch, name):
    rows = []
    for n in [9, 72, 288]:
        v = batch[:n]
        for t in range(6):
            samples = {}
            times = {}
            for fn in [gpu, cpu] if t % 2 else [cpu, gpu]:
                post = v.copy()
                msg = np.zeros((n, len(edge)))
                msg.fill(0)
                start = time.perf_counter()
                flags, kernel = fn(post, msg, 3)
                times[fn] = time.perf_counter() - start
                samples[fn] = (post, msg, flags, kernel)
            a, b, ok, _ = samples[cpu]
            x, y, passed, dev = samples[gpu]
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert np.array_equal(
                passed, np.array([fs.ecc._valid(z, begin, edge) for z in x])
            )
            if t:
                row = dict(
                    device=name,
                    packets=n,
                    repeat=t,
                    cpu_s=times[cpu],
                    gpu_s=times[gpu],
                    kernel_s=dev,
                    cpu_checks=int(sum(ok)),
                    gpu_checks=int(sum(passed)),
                    disagree=int(np.count_nonzero(passed != ok)),
                    sign_errors=int(np.count_nonzero((a < 0) != (x < 0))),
                    max_abs=np.max(abs(a - x)),
                    rms=np.sqrt(np.mean((a - x) ** 2)),
                    msg_max=np.max(abs(b - y)),
                )
                rows.append(row)
        print(
            row,
            "ratio",
            median([v["cpu_s"] for v in rows[-5:]])
            / median([v["gpu_s"] for v in rows[-5:]]),
        )
    write_csv("measurements.csv", rows)


if __name__ == "__main__":
    chip = prepare()
    print(chip)
    d, predict, obs = frames()
    print("Loaded", len(obs))
    test(np.concatenate([r[1] for r in obs]), chip)

"""Dense BDXL short trial including local thermal tables at alternate pulse widths."""

import os, sys, csv
from pathlib import Path
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
SCR = HERE / "scratch"
SCR.mkdir(exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(SCR / "numba")
sys.path.insert(0, str(HERE.parent / "robust_next"))
from groups import group_slot, band, centres
from spatial import np, smart, fit, translate, retime, score
from optical import configure, IDS, f
import thermal

WIDTHS = (688, 676, 688, 688)
BASE = 11130000
MENU = {
    "base": (2.0, 0.70, 1.18),
    "steep": (2.0, 0.70, 1.35),
    "raise": (2.0, 0.86, 1.35),
    "top": (2.0, 0.90, 1.50),
    "short": (1.55, 0.70, 1.18),
    "long": (2.60, 0.70, 1.18),
}


def library(mid, dx, ns):
    assert dx == 8
    m = thermal.MAP[mid]
    if ns == 2 and thermal.path(m, dx).exists():
        path = thermal.path(m, dx)
        return np.load(path, mmap_mode="r")
    loc = SCR / f"lib_{ns}_{mid}.npy"
    if not loc.exists():
        pc = float(thermal.thresholds(m, 2.0)(0.0))
        r = 304
        x, y = np.meshgrid(np.arange(-r, r + 0.1, dx), np.arange(0, r + 0.1, dx))
        tmp = loc.with_suffix(".tmp")
        tab = np.lib.format.open_memmap(
            tmp, mode="w+", dtype="f4", shape=(2 * thermal.NW + 1, thermal.NP, *x.shape)
        )
        for i in range(-thermal.NW, thermal.NW + 1):
            h, w = thermal.heat(m, x, y, ns + i * thermal.WD, 0.025)
            tab[i + thermal.NW] = thermal.library_plane(h, w, pc).reshape(
                thermal.NP, *x.shape
            )
        assert (
            tab[:, :, :, -1].max()
            == tab[:, :, :, 0].max()
            == tab[:, :, -1, :].max()
            == 0
        )
        tab.flush()
        del tab
        tmp.replace(loc)
    return np.load(loc, mmap_mode="r")


def captures(L, name, n, seed):
    duration, cap, gamma = MENU[name]
    lib = library(IDS[L], 8, duration)

    def setup(*args):
        # Save the two actual power sweeps. All exponent choices share their 32 probe passes.
        original = band.scan.probe
        saved = []

        def capture_probe(*a):
            assert a[0].looks == 32
            curves, cl = original(*a)
            saved.append(curves)
            return curves, cl

        band.scan.probe = capture_probe
        try:
            c, plan, frame, power = configure(*args, contrast=cap)
        finally:
            band.scan.probe = original
        (curves,) = saved
        b = power.copy()
        for i, z in enumerate(np.maximum.accumulate(curves, axis=1)):
            b[i, 1:] = np.interp(
                min(0.16, z[-1]) * cap * (np.arange(1, 8) / 7) ** gamma, z, band.scan.P
            )
        if gamma == 1.18:
            assert np.array_equal(b, power)
        assert np.all(np.diff(b, axis=1) > 0)
        return c, plan, frame, b

    def tab(mid, dx):
        assert mid == IDS[L] and dx == 8
        return lib

    old = band.slots, band.configure, f.table
    band.slots, band.configure, f.table = group_slot, setup, tab
    try:
        return band.scene(L, 143, 1.25, 32, seed, n, WIDTHS[L], 24, 0.02)
    finally:
        band.slots, band.configure, f.table = old


def test(job):
    L, name, n, seed = job
    ns, cap, gamma = MENU[name]
    s, k, t, sl = captures(*job)
    got = []
    pilots = [retime(q, 143) for q in s[:5]]
    d = fit(L, WIDTHS[L], pilots, k, (10, 40, 28), 1.0e-4)
    row = d.rx.row
    valid = d.rx.frame.keep.ravel()
    for j, sig in enumerate(s[5:]):
        v = retime(sig, 143)
        shift = smart.infer(d, v)
        a, b, m, sd = d.model
        moved = translate(v, shift)
        raw = d.initial(moved)[0][:, 0] * sd[row, 0] + m[row, 0]
        new = np.stack(
            [centres(m[r], sd[r], raw[valid & (row == r)]) for r in range(2)]
        )
        d.model = a, b, new, sd
        er, lik = d.initial(moved)
        gmi = score(lik, d, t[9 * j : 9 * j + 9])
        got.append(
            dict(
                name=name,
                L=L,
                mid=IDS[L],
                seed=seed + IDS[L],
                ns=ns,
                cap=cap,
                gamma=gamma,
                width=WIDTHS[L],
                j=j,
                shift=shift,
                slips=sl,
                gmi=gmi,
            )
        )
    print(name, L, "GMI", np.mean([r["gmi"] for r in got]), flush=True)
    return got


def jobs(mode):
    if mode == "screen":
        for a in MENU:
            for L in (0, 2):
                yield L, a, 2, BASE
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    mode = sys.argv[1]
    with get_context("spawn").Pool(2) as pool, (HERE / (mode + ".csv")).open("w") as fp:
        for i, records in enumerate(pool.imap(test, jobs(mode))):
            if i == 0:
                wr = csv.DictWriter(fp, fieldnames=list(records[0]))
                wr.writeheader()
            wr.writerows(records)
            fp.flush()

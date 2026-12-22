"""Collect identical calibrated log-likelihoods for the stress test."""

from pathlib import Path
import sys, csv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "aperture_next"))
from band import np, train, translate
from wavefit import retime
from wavelength_trials import measure
from strongest import widths

INPUT = HERE.parent / "robust_next" / "scratch"
CACHE = HERE / "scratch"
CACHE.mkdir(exist_ok=True)


def check(layer, j, out):
    z = widths[layer] + 4
    reference = (INPUT / f"stress{layer}.bin").read_bytes()
    assert len(reference) == 36 * z
    assert len(out) == 9
    for i, b in enumerate(out):
        if b is not None:
            k = j * 9 + i
            assert (
                b == reference[z * k : z * (k + 1)]
                and int.from_bytes(b[:4], "big") == layer * 1000000 + k
            )


def extract(layer):
    with np.load(INPUT / f"stress{layer}.npz") as fp:
        s, k = fp["signals"], fp["pilots"]
    assert s.shape == (9, 2, 24, 6384) and k.shape == (5, 12, 1596)
    d, sig = train(s, k, layer, 148, widths[layer])
    pilots = [retime(v, 148) for v in s[:5]]
    rows = []
    for j, view in enumerate(sig):
        out, first = measure(d, view, j, pilots, k)
        shift = d.estimates[-1]
        err, raw = d.initial(translate(view, shift))
        np.savez(CACHE / f"obs{layer}_{j}.npz", err=err, raw=raw, shift=shift)
        check(layer, j, out)
        row = dict(
            layer=layer,
            strip=j,
            width=widths[layer],
            shift=shift,
            basic=first,
            base=9 - out.count(None),
            miss="".join(str(i) for i, v in enumerate(out) if v is None) or "-",
        )
        print(row, flush=True)
        rows.append(row)
        if j == 0:
            np.savez(
                CACHE / f"model{layer}.npz",
                ids=d.ids,
                prec_nb=d.prec_nb,
                expanded=d.expanded,
                vari=d.vari,
            )
    return rows


if __name__ == "__main__":
    rows = []
    for l, w in enumerate(widths):
        rows += extract(l)
    with (HERE / "baseline.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

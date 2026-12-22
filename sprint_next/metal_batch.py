"""Adapt the Metal test to the two different packet widths and layer addresses."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "metal_next"))
# Must be imported within the child worker, which owns a single recording layer.
import metal_api
import packets
import fast_strip as fs


def setup(d):
    dim = d.size
    assert dim in (680, 692) and dim == (680 if d.layer == 1 else 692)
    begin, edge = fs.ecc._graph((dim + 8) * 8, 6120)
    assert begin.dtype.itemsize == edge.dtype.itemsize == 4
    for module in [metal_api, packets]:
        module.L = d.layer
        module.dim = dim
        module.begin, module.edge = begin, edge
    with TemporaryDirectory() as workspace:
        metal_api.SCR = Path(workspace)
        device = metal_api.prepare()
    print("metal", d.layer, device, dim, len(begin) - 1, len(edge), flush=True)


def process(d, predict, batch, rounds, soft):
    evidence = np.zeros((len(batch), 9, d.size * 8 - 32))
    result, steps, gpu, loop = packets.tile(
        d, predict, batch, rounds=rounds, capture=evidence
    )
    for i, (j, *_) in enumerate(batch):
        soft[j] = evidence[i]
    return result, steps, gpu, loop

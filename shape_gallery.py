"""Update the comparison data in the existing shape gallery fragment."""

from pathlib import Path
from base64 import b64encode
import sys
import json
import numpy as np
from scipy.spatial import cKDTree

from shape_rank import OUT, rows, interpolate
from shape_channel import find


def gallery():
    atlas = np.load(OUT / "atlas.npz")["masks"]
    values = rows()

    def record(tag, off, ticks):
        d = values[tag]
        trace = interpolate(np.array([tag]), np.array([off]), ticks)[0]
        return dict(
            id=int(tag),
            offset=round(off, 4),
            widths=d[1:4].tolist(),
            power=np.round(d[4:7], 5).tolist(),
            length=round(d[9] - d[8]),
            width=round(d[10]),
            signal=np.round(trace.sum(axis=(-1, -2)).astype(float) * 100, 5).tolist(),
            alpha=b64encode(
                np.rint(255 * atlas[tag]).astype(np.uint8).tobytes()
            ).decode(),
        )

    def nearest(q, d, size):
        a = np.sqrt(interpolate(q, d, size)).reshape(len(q), -1)
        distances, indices = cKDTree(a).query(a, k=2)
        return distances[:, 1], indices

    def dictionary(ticks, source):
        chosen = find(ticks, 5, 2, source, "split")["selected"]
        q, d = np.asarray(chosen).T
        q = q.astype(int)
        dist, nn = nearest(q, d, ticks)
        assert np.all(dist > 0)
        return dict(
            ticks=ticks,
            start=int(dist.argmin()),
            other=nn[:, 1].tolist(),
            records=[record(tag, offset, ticks) for tag, offset in zip(q, d)],
        )

    dist, nn = nearest(np.arange(len(atlas)), np.zeros(len(atlas)), 7)
    a, b = map(int, nn[dist.argmin()])
    assert a != b and np.array_equal(atlas[a], atlas[b])
    pair = dict(
        ticks=7, start=0, other=[1, 0], records=[record(x, 0.0, 7) for x in (a, b)]
    )
    return [dictionary(7, "all"), dictionary(6, "single"), pair]


if __name__ == "__main__":
    html = Path(sys.argv[1])
    start = '<script type="application/json" id="bdxl-gallery-data">'
    text = html.read_text()
    header, tail = text.split(start)
    body = tail.split("</script>", 1)[1]
    data = json.dumps(gallery(), separators=(",", ":"))
    html.write_text(header + start + data + "</script>" + body)

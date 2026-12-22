"""Weight detector differences by estimated photon, placement and energy variation."""

import numpy as np
from shape_channel import Read, pc
from medium import multiply
from mixed_marks import intensity, reduce_counts


class Weighted(Read):
    def __init__(self, *args, assumed=pc.Noise(), **kwargs):
        super().__init__(*args, **kwargs)
        self.assumed = assumed
        self.operators = {}

    def ref(self, sector):
        if sector not in self.operators:

            def feature(y):
                return 2 * np.sqrt(
                    np.maximum(
                        0,
                        reduce_counts(y, sector).reshape(len(y), -1)
                        * self.run.full_count,
                    )
                )

            ref = feature(self.templates)
            core = self.table[0][:, self.run.reach]
            jac = []
            for k, std in enumerate(
                [self.assumed.dose, self.assumed.placement, self.assumed.placement]
            ):
                change = self.deriv[0, k][:, self.run.reach] * std

                def shift(x):
                    return feature(
                        intensity(
                            self.sky[0] + x * self.ideal[0],
                            self.sky[1] + x.conj() * self.ideal[0],
                            self.run.order,
                        )
                    )

                jac.append((shift(core + change) - shift(core - change)) * 0.5)
            u, s, v = np.linalg.svd(np.stack(jac, axis=2), full_matrices=False)
            W = u * (s / np.sqrt(1 + s * s))[:, None, :]
            rw = np.einsum("kl,klm->km", ref, W)
            norm = (ref * ref).sum(1) + np.log1p(s * s).sum(1)

            def score(x):
                d = norm - 2 * multiply(x, ref.T)
                for i in range(len(jac)):
                    d -= (multiply(x, W[:, :, i].T) - rw[:, i]) ** 2
                return d

            self.operators[sector] = (ref, score, feature)
        return self.operators[sector]

    def decode(self, counts, sector, sides=None, raw=False, distance=False):
        ref, score, feature = self.ref(sector)
        obs = feature(counts / self.run.full_count)
        d = score(obs)
        est = np.argmin(d, axis=1)
        for i in range(self.run.iterations):
            tracks = {0: (est, self.ideal[est])}
            if sides:
                tracks.update(
                    {j: (value, self.ideal[value]) for j, value in sides.items()}
                )
            pred = feature(self.render(tracks))
            d = score(obs - pred + ref[est])
            nxt = d.argmin(1)
            if np.array_equal(nxt, est):
                break
            est = nxt
        if distance:
            return d
        if raw:
            return est
        return self.states[est].astype(np.uint8)

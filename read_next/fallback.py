"""Use offset correction only after a packet fails the ordinary read."""

import paired
from recenter import Center
from scan import Joint, Case, run, HARD, sys


class Keep(Center):
    def read(self, sig):
        soft, first, old, stages = Joint.read(self, sig)
        if all(x is not None for x in old):
            return soft, first, old, stages
        _, _, new, _ = Center.read(self, sig)
        assert all(a is None or b is None or a == b for a, b in zip(old, new))
        return (
            soft,
            first,
            [a if a is not None else b for a, b in zip(old, new)],
            stages,
        )


def check(job):
    paired.scan.Joint = Keep
    Keep.estimates.clear()
    out = paired.experiment(job)
    return dict(
        **out, retried=len(Keep.estimates), estimated=" ".join(map(str, Keep.estimates))
    )


def jobs():
    # Fresh validation of one fixed 616-byte layout with the 70% rule on every layer.
    for m in HARD["nominal"]:
        for shift in (0, -9, 12):
            yield (
                Case(m, 155, 616, 2680000 + m, 4, 25, 64, marker=14, rule="0.70"),
                25,
                shift,
            )


if __name__ == "__main__":
    run("fallback", jobs(), int(sys.argv[1]), check)

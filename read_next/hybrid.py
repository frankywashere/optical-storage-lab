"""Recenter rejected strips and use the 64 bits already fixed by the layout."""

from recenter import Center
from header import Header
from fallback import jobs
import paired
from scan import f, Joint, run, sys


class Both(Center, Header):
    def read(self, sig):
        # Compare against exactly the same first two stages as in fallback.Keep.
        # The public strip index is advanced once, even if applying two decodes.
        idx = self.strip
        soft, first, old, stages = Joint.read(self, sig)
        if any(x is None for x in old):
            # Center calls Header for the translated strip.
            _, _, new, _ = Center.read(self, sig)
            assert all(a is None or b is None or a == b for a, b in zip(old, new))
            old = [a if a is not None else b for a, b in zip(old, new)]
        if any(x is None for x in old):
            self.strip = idx
            _, _, new, _ = Header.read(self, sig)
            assert all(a is None or b is None or a == b for a, b in zip(old, new))
            old = [a if a is not None else b for a, b in zip(old, new)]
        self.strip = idx + 1
        return soft, first, old, stages


def trial(job):
    paired.scan.Joint = Both
    Both.estimates.clear()
    Both.layer = f.MAP[job[0].mid]["layer"]
    r = paired.experiment(job)
    return dict(
        **r, retried=len(Both.estimates), estimated=" ".join(map(str, Both.estimates))
    )


if __name__ == "__main__":
    run("hybrid", jobs(), int(sys.argv[1]), trial)

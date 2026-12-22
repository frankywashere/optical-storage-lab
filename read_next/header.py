"""Recheck the recorded address and size constraints inside the packet decoder."""

import scan
from scan import f, Joint, run, cases, replace, np, sys
from experiment import margins
from levels import mix


class Header(Joint):
    def __init__(self, *args):
        super().__init__(*args)
        self.strip = 0
        self.restored = 0

    def read(self, sig):
        soft, initial, packets, stages = super().read(sig)
        pos = self.strip * 9 + self.layer * 1000000
        self.strip += 1
        if all(p is not None for p in packets):
            return soft, initial, packets, stages
        # A fixed format tells us the length and local position. CRC and all
        # contents remain unknown. Code is [length, CRC, address, payload, parity].
        known = np.zeros_like(soft)
        for j, row in enumerate(known):
            target = self.size.to_bytes(4, "big") + (pos + j).to_bytes(4, "big")
            mask = np.zeros_like(row)
            mask[np.r_[0:32, 64:96]] = 32 * (
                1.0 - 2.0 * np.unpackbits(np.frombuffer(target, dtype="u1"))
            )
            row[:] = mask[mix(3)]
        err, raw = self.initial(sig)
        logp = raw
        for step in range(5):
            bits = margins(logp)[self.ids].reshape(9, -1)
            bits = np.where(known != 0, known, bits)
            for j, p in enumerate(packets):
                if p is not None:
                    continue
                answer = f.decode(bits[j], 3, self.size)
                if answer is not None and int.from_bytes(answer[:4], "big") == pos + j:
                    packets[j] = answer
                    self.restored += 1
            if all(p is not None for p in packets):
                break
            upd = self.retry(err, raw, bits, logp, packets)
            logp = upd if step == 0 else 0.7 * upd + 0.3 * logp
        return soft, initial, packets, stages


def trial(c):
    Header.layer = f.MAP[c.mid]["layer"]
    scan.Joint = Header
    return scan.test(c)


def jobs():
    for c in cases("fine"):
        yield replace(c, width=616, rule="0.70")


if __name__ == "__main__":
    run("header", jobs(), int(sys.argv[1]), trial)

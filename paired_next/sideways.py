"""Try to undo a common lateral shift using only acquired rows.
The reader chooses a correction without access to the imposed position or the payload.
"""

import numpy as np
from framed import advance, decode


def undo(signal, amount):
    if not amount:
        return signal
    a = np.sqrt(np.maximum(1e-6, signal))
    a[1::2] = np.roll(a[1::2], 2, axis=1)
    fy = np.fft.rfftfreq(len(a), 160)
    # Near the cross-row Nyquist frequency the two possible signs get similar weight.
    # Taper towards zero rather than trying to fully separate aliases.
    taper = np.clip((1 / 320 - fy) / 0.00065, 0, 1)
    ph = np.exp(-2j * np.pi * fy * amount * taper)[:, None]
    return advance(np.fft.irfft(np.fft.rfft(a, axis=0) * ph, axis=0) ** 2)


def search(rx, sig, model, size):
    scores = []
    banks = []
    for amount in [0, -6, 6, -12, 12, -18, 18, -24, 24, -30, 30]:
        ll = rx.margins(undo(sig, amount), model)
        scores.append(np.logaddexp(0, -np.abs(ll)).mean())
        banks.append((amount, ll))
    amount, ll = banks[np.argmin(scores)]
    return amount, [(decode(a, 3, size), a) for a in ll]

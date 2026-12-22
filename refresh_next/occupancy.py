"""Inspect shade counts only. A reversible public scrambler evens repetitive inputs."""

from renew import HERE, f, np, csv


def counts():
    with (HERE / "occupancy.csv").open("w") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=[
                "source",
                "scramble",
                "sites",
                "modal_share",
                "min_bin",
                "max_bin",
                "counts",
            ],
        )
        writer.writeheader()
        for name in ("zero", "ff", "random"):
            for scramble in (False, True):
                bins = np.zeros(8, dtype=np.int64)
                for k in range(9):
                    rng = np.random.default_rng([753, k])
                    payload = {
                        "zero": bytes(616),
                        "ff": bytes([255]) * 616,
                        "random": rng.bytes(616),
                    }[name]
                    mask = (
                        np.random.default_rng([807, k]).bytes(616)
                        if scramble
                        else bytes(616)
                    )
                    transformed = bytes(
                        a ^ b for a, b in zip(payload, mask, strict=True)
                    )
                    assert (
                        bytes(a ^ b for a, b in zip(transformed, mask, strict=True))
                        == payload
                    )
                    x, _ = f.encoded(k.to_bytes(4, "big") + transformed, 3)
                    bins += np.bincount(x.ravel(), minlength=8)
                assert sum(bins) == 18360
                writer.writerow(
                    dict(
                        source=name,
                        scramble=int(scramble),
                        sites=sum(bins),
                        modal_share=bins.max() / bins.sum(),
                        min_bin=min(bins),
                        max_bin=max(bins),
                        counts=" ".join(map(str, bins)),
                    )
                )


if __name__ == "__main__":
    counts()

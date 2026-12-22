import csv, sys
from collections import defaultdict


def count(source):
    out = defaultdict(list)
    for a in csv.DictReader(open("results/" + source + ".csv")):
        out[
            tuple(
                a[k]
                for k in ("profile", "pitch", "user", "span", "marker", "mode", "gb")
            )
        ].append(a)
    for k, v in out.items():

        def total(c):
            return sum(int(a[c]) for a in v)

        print(
            *k[:-1],
            round(float(k[-1]), 2),
            total("exact"),
            "/",
            total("files"),
            "slips",
            total("slips"),
            "max BER",
            round(max(float(a["ber"]) for a in v) * 100, 2),
            "fail",
            [a["mid"] for a in v if a["exact"] != a["files"]],
        )


if __name__ == "__main__":
    for src in sys.argv[1:]:
        count(src)

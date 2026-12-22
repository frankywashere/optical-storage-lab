import sys, csv, collections, numpy as np


def summarize(name):
    rows = list(csv.DictReader(open("results/" + name + ".csv")))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[
            tuple(
                r[k]
                for k in ["profile", "kind", "mode", "span", "height", "bow", "radial"]
            )
        ].append(r)
    print(name, len(rows))
    for k, g in groups.items():
        print(
            *k,
            len(g),
            sum(int(a["exact"]) for a in g),
            "/",
            sum(int(a["files"]) for a in g),
            "ber",
            round(np.mean([float(a["ber"]) for a in g]), 4),
            "max",
            round(max([float(a["ber"]) for a in g]), 4),
            "slip",
            sum(int(a["slips"]) for a in g),
            "clip",
            sum(int(a["clips"]) for a in g),
            "gb",
            round(float(g[0]["gb"]), 2),
            "failed",
            [a["mid"] for a in g if a["files"] != a["exact"]][:15],
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        summarize(name)

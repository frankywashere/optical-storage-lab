"""One disjoint 50-patch block per layer and design. Freeze settings before scoring."""

from dataclasses import replace, asdict
import json
from drive_write import OUT, program, reference, N
from drive_confirm import fast
from drive_refine import best
from drive_channel import train, capture, test
from drive_search import budget


def main():
    groups = []
    for design in (best(1, 180), fast(225)):
        for layer in range(4):
            d = replace(design, layer=layer)
            assert d.check == 32
            start = 8100000 + 1000 * d.tracks + 100 * layer
            cal = [capture(d, seed) for seed in (start, start + 1)]
            rx = train(d, records=cal)
            tests = []
            for seed in range(start + 2, start + 50):
                item = test(d, rx, capture(d, seed))
                tests.append(dict(seed=seed, **item))
            r = dict(
                design=asdict(d),
                **budget(d),
                relative_power=(program(d)[0] / reference()).tolist(),
                data_bytes=len(tests) * (243 - d.check) * d.bits,
                passed=sum(i["ok"] for i in tests),
                ber=sum(i["errors"] for i in tests) / (N * d.bits * len(tests)),
                tests=tests,
            )
            print(d.gb, d.layer, r["data_bytes"], r["passed"], r["ber"], flush=True)
            groups.append(r)
            (OUT / "holdout.json").write_text(json.dumps(groups, indent=1) + "\n")


if __name__ == "__main__":
    main()

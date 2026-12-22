"""Repeat the two economically interesting sizes independently."""

from sl_files import run

if __name__ == "__main__":
    jobs = [
        (i, p, 800000000 + i * 1000000 + delta, 0.005, ret)
        for (delta, ret) in [(0, 0.18), (10000000, 0.12)]
        for p in [184, 162]
        for i in range(3)
    ]
    jobs += [
        (i, p, 820000000 + i * 1000000, 0.0075, 0.18)
        for p in [184, 162]
        for i in range(3)
    ]
    run("validation", jobs)

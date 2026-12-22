from zigzag import run

if __name__ == "__main__":
    jobs = [
        (f"sl{i}_{tag}_heat_correct", p, 16, 870000000 + 1000000 * i + shift, w)
        for (tag, shift) in [("half", 0), ("half", 10000000), ("full", 20000000)]
        for p, w in [(120, 2600), (96, 2600)]
        for i in (0, 1, 2)
    ]
    run("validation", jobs)

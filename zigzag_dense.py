from zigzag import run

if __name__ == "__main__":
    jobs = [
        (f"sl{i}_{tag}_heat_correct", 77, 16, 870000000 + 1000000 * i + shift, w)
        for (tag, shift, w) in [
            ("half", 0, 2100),
            ("half", 10000000, 2100),
            ("full", 20000000, 2100),
            ("half", 0, 2700),
        ]
        for i in (0, 1, 2)
    ]
    run("dense", jobs)

from rate import DEV, HARD, run, timing

if __name__ == "__main__":
    run(
        "pilots",
        timing,
        [
            (m, c, 1700000 + i * 1000 + m)
            for i, c in enumerate(HARD)
            for m in sorted(set(DEV) | set(HARD[c]))
        ],
        4,
    )

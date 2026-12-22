from area_rx import perform, schedule, sys, get_context

if __name__ == "__main__":
    n, tag, *layers = sys.argv[1:]
    N = int(tag[-1])
    name = "test" if tag in ("long3", "slow2") else "full"
    jobs = [
        (name, N, L, tag, schedule(name, N, tag, L), 3 if name == "test" else 2)
        for L in (list(map(int, layers)) or range(4))
    ]
    with get_context("spawn").Pool(int(n)) as pool:
        pool.map(perform, jobs, chunksize=1)

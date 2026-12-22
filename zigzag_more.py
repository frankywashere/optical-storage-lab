from zigzag import run

if __name__ == "__main__":
    seed = 851000000
    jobs = [("half_heat_correct", 77, 16, seed), ("full_heat_correct", 77, 16, seed)]
    jobs += [
        (f"sl{i}_half_heat_correct", p, 16, seed)
        for p in (120, 96, 77)
        for i in (0, 1, 2)
    ]
    run("more", jobs)

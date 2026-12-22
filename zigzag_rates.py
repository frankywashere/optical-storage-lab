from zigzag import run

if __name__ == "__main__":
    run(
        "rates",
        [
            (f"sl{i}_half_heat_correct", p, 16, 851000000, w)
            for p, w in ((120, 2600), (96, 2100), (77, 1700), (96, 2600), (77, 2100))
            for i in (0, 1, 2)
        ],
    )

from zigzag import run

if __name__ == "__main__":
    run(
        "equalized",
        [
            (f"sl{i}_half_heat_correct_ac_eq", p, 16, 870000000 + 1000000 * i, w)
            for p, w in [(77, 2100), (120, 2600)]
            for i in (0, 1, 2)
        ],
    )

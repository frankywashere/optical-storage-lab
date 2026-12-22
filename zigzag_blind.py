from zigzag import run

if __name__ == "__main__":
    run(
        "unseen",
        [
            (f"sl{i}_half_heat_correct_ac_eq", 77, 16, 900000000 + 1000000 * i, 2100)
            for i in range(3, 9)
        ],
    )

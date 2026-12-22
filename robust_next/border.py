"""A 24-row scene, scoring 12 centre rows. Search for recoverable payloads at both error settings."""

from combined import run, sys

regular = (680, 680, 664, 664)
raised = (664, 664, 652, 652)
candidate = (672, 672, 660, 660)
if __name__ == "__main__":
    run(
        [
            ("rough", raised, 148, 1.25, 16, 0.02, 9030000, 4),
            ("tall", candidate, 148, 1.25, 16, 0.02, 9030000, 4),
            ("tight", regular, 143, 1, 16, 0.02, 9030000, 4),
            ("stretch", (688, 688, 672, 672), 143, 1, 16, 0.02, 9030000, 4),
        ],
        int(sys.argv[1]),
        "border",
    )

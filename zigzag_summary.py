"""Check the file accounting, then export results for review."""

import csv
import json
from collections import Counter
from comp_joint import Joint
from sl_files import OUT as SL, cost
from tl_trial import budget
from zigzag import OUT


def summarize():
    rows = []
    for folder in [SL, OUT]:
        for f in sorted(folder.glob("*.json")):
            if f.name == "br3.json":
                continue
            for i, r in enumerate(json.loads(f.read_text())):
                single = folder == SL or r["tag"].startswith("sl")
                width = r.get("width", 3400)
                code = Joint(width, 2)
                calc = cost(r["pitch"], code) if single else budget(r["pitch"], code)
                details = r.get("sections", r.get("layers"))
                assert r["gb"] == calc["gb"] and code.payload == r["bytes"]
                assert r["wrong_blocks"] == 0 and not r["wrong_file"]
                assert r["exact"] == (r["final_lost"] <= 2)
                row = dict(
                    series=folder.name + "/" + f.stem,
                    medium="SL" if single else "TL",
                    seed=r["seed"],
                    mode=r.get("tag", "one_row"),
                    model=r.get("profile", ""),
                    pitch_nm=r["pitch"],
                    width=width,
                    payload_bytes=r["bytes"],
                    projected_GB=round(r["gb"], 5),
                    power_sd=r.get("power_sd", details[0].get("power_sd", "")),
                    reads=r.get("looks", 16),
                    raw_errors=sum(
                        v.get("errors", v.get("bit_errors", 0)) for v in details
                    ),
                    rejected_before_retry=r["lost"],
                    rejected_final=r["final_lost"],
                    exact=r["exact"],
                )
                rows.append(row)
    with (OUT / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Runs", len(rows), "distinct seeds", len({r["seed"] for r in rows}))
    print(Counter((r["series"], r["exact"]) for r in rows))


if __name__ == "__main__":
    summarize()

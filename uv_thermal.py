"""Keep thermal write assumptions identical at all read wavelengths."""

from uv_read import OUT, select, z, get_context, json

if __name__ == "__main__":
    rows = []
    for w in (355, 405, 266, 380):
        with get_context("spawn").Pool(3, initializer=select, initargs=(w,)) as pool:
            for tag in ("half_heat_correct", "ideal_heat"):
                row = z.trial(pool, tag, 62.25, 16, 1000000000)
                rows.append(dict(wavelength_nm=w, **row))
                (OUT / "thermal.json").write_text(json.dumps(rows, indent=2) + "\n")

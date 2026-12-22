"""Follow-up layouts. Retain unmodified layers, changing just the first two."""

from scan import cases, replace, run, sys


def more(tag):
    if tag == "room":
        for c in cases("proof"):
            if c.mid in (140, 141):
                yield replace(c, width=616)
    elif tag == "faint":
        for c in cases("proof"):
            if c.mid in (140, 141):
                yield replace(c, width=616, rule="0.70")
    elif tag == "panel":
        for c in cases("hold"):
            yield replace(c, width=616, rule="0.70", strips=3)
    elif tag in ("check", "alternatives"):
        for c in cases("fine" if tag == "check" else "hold"):
            yield replace(c, width=616)
    else:
        raise ValueError(tag)


if __name__ == "__main__":
    run(sys.argv[1], more(sys.argv[1]), int(sys.argv[2]))

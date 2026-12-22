def reload_packet(folder, L, w, prefix="decoded"):
    buf = (folder / f"{prefix}{L}.bin").read_bytes()
    assert len(buf) == 180 * (w + 1)
    packets = []
    for t in range(0, len(buf), w + 1):
        assert buf[t] in (0, 1)
        u = buf[t + 1 : t + w + 1]
        assert buf[t] or u == bytes(w)
        packets.append(u if buf[t] else None)
    return packets

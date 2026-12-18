"""Compares two PNG renders of m2_patterns.usda per quad: mean absolute difference of 8-bit
values over the centre of each quad. Standard library only. Exits 1 when a quad is off by more
than 3 / 255 on average.

Usage: python3 compare_patterns.py ours.png reference.png Name1,Name2,...  (the quads in order)
"""
import struct
import sys
import zlib


def read_png(path):
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w = 8, b"", 0
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            assert depth == 8 and body[12] == 0
            ch = {2: 3, 6: 4}[ctype]
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = w * ch
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            a = line[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else (b if pb <= pc else c))) & 255
        rows.append(line)
        prev = line
    return w, h, ch, rows


def main():
    wa, ha, ca, a = read_png(sys.argv[1])
    wb, hb, cb, b = read_png(sys.argv[2])
    assert (wa, ha) == (wb, hb)
    names = sys.argv[3].split(",")
    # The layout of make_patterns.py: quads 3 units wide, 3.3 apart, 16 units from a 50 mm lens
    # with a 36 mm aperture. Pixels per unit at the quads:
    scale = 50.0 / 16.0 / 18.0 * (wa / 2)
    worst = 0.0
    for i, name in enumerate(names):
        cx = -3.3 + (i % 3) * 3.3
        cy = 1.65 - (i // 3) * 3.3
        px, py = wa / 2 + cx * scale, ha / 2 - cy * scale
        half = int(1.2 * scale)
        total, n, big = 0.0, 0, 0
        for y in range(int(py) - half, int(py) + half):
            for x in range(int(px) - half, int(px) + half):
                for k in range(3):
                    d = abs(a[y][x * ca + k] - b[y][x * cb + k])
                    total += d
                    big += d > 8
                    n += 1
        mean = total / n
        worst = max(worst, mean)
        print(f"{name:10s} mean |diff| {mean:6.2f} / 255, {100.0 * big / n:5.2f}% of values off by > 8")
    return 0 if worst < 3.0 else 1


if __name__ == "__main__":
    sys.exit(main())

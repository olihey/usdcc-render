"""Writes the test textures of tests/scenes/m2_materials.usda, with the standard library only.

grid.png   sRGB colour: red grows with s, green with t, blue checks 8 x 8; the corner at
           st = (0, 0) is white, so a flipped or mirrored lookup shows.
bumps.png  a tangent-space normal map of round bumps, raw.

Usage: python3 make_textures.py [output folder]
"""

import math
import struct
import sys
import zlib
from pathlib import Path

SIZE = 256


def write_png(path, rows):
    """rows: SIZE rows of SIZE (r, g, b) tuples, top row first, 8-bit."""
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in rows)

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def grid():
    rows = []
    for y in range(SIZE):
        t = 1.0 - (y + 0.5) / SIZE  # image rows run top to bottom, t bottom to top
        row = []
        for x in range(SIZE):
            s = (x + 0.5) / SIZE
            if s < 0.125 and t < 0.125:
                row.append((255, 255, 255))
                continue
            check = (int(s * 8) + int(t * 8)) % 2
            row.append((int(255 * s), int(255 * t), 200 if check else 40))
        rows.append(row)
    return rows


def bumps():
    rows = []
    cells = 4
    for y in range(SIZE):
        t = 1.0 - (y + 0.5) / SIZE
        row = []
        for x in range(SIZE):
            s = (x + 0.5) / SIZE
            # A height field of round bumps; the normal is (-dh/ds, -dh/dt, 1).
            u = (s * cells) % 1.0 - 0.5
            v = (t * cells) % 1.0 - 0.5
            r2 = u * u + v * v
            dhdu = dhdv = 0.0
            if r2 < 0.16:
                k = 0.5 * math.pi / 0.4
                r = math.sqrt(r2) or 1e-6
                slope = -0.6 * math.sin(k * r) * k
                dhdu = slope * u / r
                dhdv = slope * v / r
            n = (-dhdu, -dhdv, 1.0)
            length = math.sqrt(sum(c * c for c in n))
            row.append(tuple(int(round(255 * (c / length * 0.5 + 0.5))) for c in n))
        rows.append(row)
    return rows


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    out.mkdir(parents=True, exist_ok=True)
    write_png(out / "grid.png", grid())
    write_png(out / "bumps.png", bumps())


if __name__ == "__main__":
    main()

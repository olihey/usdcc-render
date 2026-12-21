"""Checks the installed plugin over OpenUSD: that OpenUSD finds and loads hdUcr, and that it
renders usdcc's check.usda red enough and bright enough, as usdcc's own check of the pack does.

    python tools/ci/check_plugin.py <usdcc's check.usda>

Run with OpenUSD's Python bindings importable (PYTHONPATH) and its libraries found (PATH on
Windows, DYLD_LIBRARY_PATH on macOS), the plugin copied into OpenUSD's plugin/usd.
"""

import os
import struct
import sys
import tempfile
import time
import zlib

from pxr import Plug, Tf, Usd, UsdAppUtils, UsdGeom


def read_png(path):
    """Width, height, channels and rows of an 8-bit PNG."""
    data = open(path, "rb").read()
    offset, chunks, header = 8, b"", None
    while offset < len(data):
        length, kind = struct.unpack(">I4s", data[offset:offset + 8])
        body = data[offset + 8:offset + 8 + length]
        header = body if kind == b"IHDR" else header
        chunks += body if kind == b"IDAT" else b""
        offset += 12 + length
    width, height, _depth, colour = struct.unpack(">IIBB", header[:10])
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[colour]
    raw, stride, rows, prev = zlib.decompress(chunks), width * channels, [], bytearray(width * channels)
    for row in range(height):
        filt = raw[row * (stride + 1)]
        line = bytearray(raw[row * (stride + 1) + 1:(row + 1) * (stride + 1)])
        for i in range(stride):
            left = line[i - channels] if i >= channels else 0
            up = prev[i]
            corner = prev[i - channels] if i >= channels else 0
            p = left + up - corner
            pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
            paeth = left if (pa <= pb and pa <= pc) else (up if pb <= pc else corner)
            line[i] = (line[i] + (0, left, up, (left + up) // 2, paeth)[filt]) & 255
        rows.append(line)
        prev = line
    return width, height, channels, rows


def main():
    scene = sys.argv[1]
    plugin = Plug.Registry().GetPluginWithName("hdUcr")
    assert plugin is not None, "OpenUSD did not find hdUcr"
    assert plugin.Load(), "hdUcr failed to load"
    listed = {t.typeName for t in Plug.Registry.GetAllDerivedTypes(Tf.Type.FindByName("HdRendererPlugin"))}
    assert "HdUcrRendererPlugin" in listed, f"HdUcrRendererPlugin missing from {listed}"

    picture = os.path.join(tempfile.mkdtemp(), "check.png")
    stage = Usd.Stage.Open(scene)
    camera = next(UsdGeom.Camera(p) for p in stage.Traverse() if p.IsA(UsdGeom.Camera))
    recorder = UsdAppUtils.FrameRecorder("HdUcrRendererPlugin", False)
    recorder.SetImageWidth(320)
    t0 = time.time()
    recorder.Record(stage, camera, Usd.TimeCode.Default(), picture)
    dt = time.time() - t0

    width, height, channels, rows = read_png(picture)
    stride = width * channels
    colour = min(channels, 3)
    mean = sum(line[i] for line in rows for i in range(stride) if i % channels < colour) / (width * height * colour * 255.0)
    red = sum(line[i] for line in rows for i in range(0, stride, channels))
    green = sum(line[i] for line in rows for i in range(1, stride, channels))
    ratio = red / max(green, 1)
    print(f"check.usda rendered {width}x{height} in {dt:.1f}s: mean={mean:.3f}, red/green={ratio:.2f}")
    assert mean >= 0.05, f"Rendered image too dark: mean={mean:.3f}"
    assert ratio >= 1.1, f"Rendered material not red enough: ratio={ratio:.2f}"


if __name__ == "__main__":
    main()

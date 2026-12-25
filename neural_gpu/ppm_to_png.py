"""Zero-dependency stdlib PPM -> crisp upscaled 3-in-1 PNG showcase for the 100% Neural SIMD GPU."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def read_ppm(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    idx = 0
    tokens: list[bytes] = []
    while len(tokens) < 4:
        while data[idx] in b" \t\r\n":
            idx += 1
        start = idx
        while data[idx] not in b" \t\r\n":
            idx += 1
        tokens.append(data[start:idx])
    idx += 1  # single whitespace after maxval
    assert tokens[0] == b"P6"
    return int(tokens[1]), int(tokens[2]), data[idx:]


def write_png(path: Path, width: int, height: int, rgb: bytes) -> None:
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def main() -> None:
    d = Path(__file__).resolve().parent
    names = ("frame_xor_fractal.ppm", "frame_geometry_2d.ppm", "frame_checker_light.ppm")
    imgs = [read_ppm(d / n) for n in names]
    w, h = imgs[0][0], imgs[0][1]
    scale = 4
    gap = 8
    out_w = 3 * w * scale + 4 * gap
    out_h = h * scale + 2 * gap
    canvas = bytearray([18, 20, 28] * (out_w * out_h))

    for k, (_, _, pixels) in enumerate(imgs):
        ox = gap + k * (w * scale + gap)
        oy = gap
        for y in range(h):
            for x in range(w):
                off = (y * w + x) * 3
                r, g, b = pixels[off], pixels[off + 1], pixels[off + 2]
                for sy in range(scale):
                    row_base = ((oy + y * scale + sy) * out_w + (ox + x * scale)) * 3
                    for sx in range(scale):
                        p = row_base + sx * 3
                        canvas[p] = r
                        canvas[p + 1] = g
                        canvas[p + 2] = b

    out_png = d / "neural_gpu_showcase.png"
    write_png(out_png, out_w, out_h, bytes(canvas))
    print(f"Wrote {out_png.name} ({out_w}x{out_h}, {out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

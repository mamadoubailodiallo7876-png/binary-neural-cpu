"""Generate 120 bit-exact IEEE-754 binary32 (FP32) test vectors (FADD, FSUB, FMUL)
using Python/NumPy float32 (real x86 hardware IEEE-754 silicon reference) for tb_fpu_ieee754.v!
"""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np


def f2u(x: float) -> int:
    return struct.unpack(">I", struct.pack(">f", np.float32(x)))[0]


def main() -> None:
    rng = np.random.default_rng(2026)
    cases: list[tuple[int, int, int, int]] = []  # (op, a_hex, b_hex, exp_hex)

    # Edge & iconic cases
    pairs = [
        (1.5, 2.25),
        (3.1415927, 2.0),
        (-123.456, 78.9),
        (100.0, 100.0),
        (0.0, 42.5),
        (-0.0, -0.0),
        (1e10, 1e-2),
        (1e20, 1e20),        # Mul -> Inf
        (-0.0001234, 0.0001235),
        (float("inf"), 5.0),
    ]
    for a_v, b_v in pairs:
        fa, fb = np.float32(a_v), np.float32(b_v)
        with np.errstate(all="ignore"):
            cases.append((0, f2u(fa), f2u(fb), f2u(np.float32(fa + fb))))
            cases.append((1, f2u(fa), f2u(fb), f2u(np.float32(fa - fb))))
            cases.append((2, f2u(fa), f2u(fb), f2u(np.float32(fa * fb))))

    # 90 random normal float32 tests across wide exponent ranges (30 FADD, 30 FSUB, 30 FMUL)
    for _ in range(30):
        a_v = float(rng.uniform(-1000.0, 1000.0)) * (2.0 ** int(rng.integers(-20, 20)))
        b_v = float(rng.uniform(-1000.0, 1000.0)) * (2.0 ** int(rng.integers(-20, 20)))
        fa, fb = np.float32(a_v), np.float32(b_v)
        cases.append((0, f2u(fa), f2u(fb), f2u(np.float32(fa + fb))))
        cases.append((1, f2u(fa), f2u(fb), f2u(np.float32(fa - fb))))
        cases.append((2, f2u(fa), f2u(fb), f2u(np.float32(fa * fb))))

    out_dir = Path(__file__).resolve().parent
    lines = [f"{op:08X} {a:08X} {b:08X} {e:08X}" for op, a, b, e in cases]
    (out_dir / "fpu_vectors.hex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(cases)} bit-exact IEEE-754 FP32 test vectors -> fpu_vectors.hex")


if __name__ == "__main__":
    main()

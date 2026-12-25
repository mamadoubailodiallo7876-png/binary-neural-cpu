"""Export trained neural logic weights from neural_circuits_weights.json to C++ header neural_gpu_weights.h."""

from __future__ import annotations

import json
from pathlib import Path


def fmt_2d(mat: list[list[float]], name: str) -> str:
    rows, cols = len(mat), len(mat[0])
    body = ",\n".join("    {" + ", ".join(f"{v:.8f}f" for v in row) + "}" for row in mat)
    return f"static constexpr float {name}[{rows}][{cols}] = {{\n{body}\n}};\n"


def fmt_1d(vec: list[float], name: str) -> str:
    return f"static constexpr float {name}[{len(vec)}] = {{" + ", ".join(f"{v:.8f}f" for v in vec) + "};\n"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    w = json.loads((root / "neural_alu" / "neural_circuits_weights.json").read_text(encoding="utf-8"))

    lines = [
        "// Auto-generated from neural_alu/neural_circuits_weights.json (exact PyTorch weights)",
        "#pragma once",
        "",
    ]
    for key, prefix in (("adder", "ADD"), ("bitwise", "BIT"), ("mux2", "MUX")):
        blk = w[key]
        lines.append(fmt_2d(blk["w1"], f"{prefix}_W1"))
        lines.append(fmt_1d(blk["b1"], f"{prefix}_B1"))
        lines.append(fmt_2d(blk["w2"], f"{prefix}_W2"))
        lines.append(fmt_1d(blk["b2"], f"{prefix}_B2"))

    out = Path(__file__).resolve().parent / "neural_gpu_weights.h"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {out.name} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

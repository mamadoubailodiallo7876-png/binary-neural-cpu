"""Export trained PyTorch NeuralCPU weights (addsub, logic, mux) to a Java class."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "neural_cpu"))
from neural_cpu import NeuralCPU


def fmt_java_array(name: str, tensor: torch.Tensor) -> str:
    flat = tensor.detach().cpu().contiguous().view(-1).tolist()
    # Chunk into lines of 10 floats for readability and javac comfort
    chunks = []
    for i in range(0, len(flat), 10):
        chunks.append("        " + ", ".join(f"{v:.6f}f" for v in flat[i : i + 10]))
    body = ",\n".join(chunks)
    return f"    public static final float[] {name} = {{\n{body}\n    }};\n"


def main() -> None:
    app_dir = Path(__file__).resolve().parent
    ckpt_path = app_dir.parent / "neural_cpu" / "best_neural_cpu.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cpu = NeuralCPU()
    cpu.load_state_dict(ckpt["model_state_dict"])
    cpu.eval()

    pkg_dir = app_dir / "src" / "com" / "binaryneural" / "cpu"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    parts = [
        "package com.binaryneural.cpu;",
        "",
        "// Auto-generated from best_neural_cpu.pt (exact trained PyTorch weights)",
        "public final class NeuralWeights {",
        fmt_java_array("ADDSUB_W1", cpu.addsub.net[0].weight),
        fmt_java_array("ADDSUB_B1", cpu.addsub.net[0].bias),
        fmt_java_array("ADDSUB_W2", cpu.addsub.net[2].weight),
        fmt_java_array("ADDSUB_B2", cpu.addsub.net[2].bias),
        fmt_java_array("ADDSUB_W3", cpu.addsub.net[4].weight),
        fmt_java_array("ADDSUB_B3", cpu.addsub.net[4].bias),
        fmt_java_array("LOGIC_W1", cpu.logic.net[0].weight),
        fmt_java_array("LOGIC_B1", cpu.logic.net[0].bias),
        fmt_java_array("LOGIC_W2", cpu.logic.net[2].weight),
        fmt_java_array("LOGIC_B2", cpu.logic.net[2].bias),
        fmt_java_array("LOGIC_W3", cpu.logic.net[4].weight),
        fmt_java_array("LOGIC_B3", cpu.logic.net[4].bias),
        fmt_java_array("MUX_W1", cpu.mux.net[0].weight),
        fmt_java_array("MUX_B1", cpu.mux.net[0].bias),
        fmt_java_array("MUX_W2", cpu.mux.net[2].weight),
        fmt_java_array("MUX_B2", cpu.mux.net[2].bias),
        "}",
    ]
    out_file = pkg_dir / "NeuralWeights.java"
    out_file.write_text("\n".join(parts), encoding="utf-8")
    print(f"Exported NeuralWeights.java ({out_file.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

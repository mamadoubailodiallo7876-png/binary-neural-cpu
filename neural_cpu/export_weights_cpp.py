"""Export trained PyTorch weights of NeuralCPU (addsub, logic, mux) to a C++ header."""

from __future__ import annotations

from pathlib import Path
import torch

from neural_cpu import NeuralCPU


def fmt_array(name: str, tensor: torch.Tensor) -> str:
    flat = tensor.detach().cpu().contiguous().view(-1).tolist()
    vals = ", ".join(f"{v:.7f}f" for v in flat)
    return f"static const float {name}[{len(flat)}] = {{{vals}}};\n"


def main() -> None:
    base = Path(__file__).resolve().parent
    ckpt = torch.load(base / "best_neural_cpu.pt", map_location="cpu", weights_only=False)
    cpu = NeuralCPU()
    cpu.load_state_dict(ckpt["model_state_dict"])
    cpu.eval()

    lines = [
        "#pragma once",
        "// Auto-generated from best_neural_cpu.pt (exact trained PyTorch weights)",
        "",
    ]

    # AddSub: Linear(4,32), Linear(32,32), Linear(32,2)
    lines.append(fmt_array("ADDSUB_W1", cpu.addsub.net[0].weight))
    lines.append(fmt_array("ADDSUB_B1", cpu.addsub.net[0].bias))
    lines.append(fmt_array("ADDSUB_W2", cpu.addsub.net[2].weight))
    lines.append(fmt_array("ADDSUB_B2", cpu.addsub.net[2].bias))
    lines.append(fmt_array("ADDSUB_W3", cpu.addsub.net[4].weight))
    lines.append(fmt_array("ADDSUB_B3", cpu.addsub.net[4].bias))

    # Logic: Linear(5,40), Linear(40,40), Linear(40,1)
    lines.append(fmt_array("LOGIC_W1", cpu.logic.net[0].weight))
    lines.append(fmt_array("LOGIC_B1", cpu.logic.net[0].bias))
    lines.append(fmt_array("LOGIC_W2", cpu.logic.net[2].weight))
    lines.append(fmt_array("LOGIC_B2", cpu.logic.net[2].bias))
    lines.append(fmt_array("LOGIC_W3", cpu.logic.net[4].weight))
    lines.append(fmt_array("LOGIC_B3", cpu.logic.net[4].bias))

    # Mux: Linear(3,24), Linear(24,1)
    lines.append(fmt_array("MUX_W1", cpu.mux.net[0].weight))
    lines.append(fmt_array("MUX_B1", cpu.mux.net[0].bias))
    lines.append(fmt_array("MUX_W2", cpu.mux.net[2].weight))
    lines.append(fmt_array("MUX_B2", cpu.mux.net[2].bias))

    out_path = base / "neural_weights.h"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported exact neural weights to {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

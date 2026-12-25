# Binary Neural CPU, Quad-Tile 1024-MAC AI SoC, 2D CNN & Hardware Mini-LLM

[![Hardware & Neural CI](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml/badge.svg)](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml)

Projet complet de bout en bout explorant le calcul binaire depuis les réseaux de neurones jusqu'à la conception matérielle synthétisable en Verilog (simulée sur `iverilog` et synthétisée sur FPGA Lattice ECP5 avec `yosys` — **38/38 vérifications CI PASS**) :

1. **IA Arithmétique Binaire 8 bits & 16 bits** — MLP résiduel avec boucle d'auto-amélioration (`98,02 %` exact en 8 bits)
2. **Neural ALU N-bits (8 → 512 bits)** — **1 640 paramètres**, **100,00 % exact** (`1 043/1 043` au stress test) sur `+`, `-`, `×`, `÷`, `%`, `√`, `^` et `powmod`
3. **Neural CPU & Neural Computer 4 cœurs (Python & C++ natif)** — 5 modules neuronaux, pile `CALL/RET`, écran virtuel 16×16 et accélération **~154× en C++ natif**
4. **Processeurs 32 bits, SoC IA Quad-Tile 1 024-MAC & Périphériques Matériels en Verilog** :
   - CPU RISC monocycle, 4 cœurs Pipelinés + Prédicteur 2 bits (`99 %`), Superscalaire Dual-Issue + Cache L1 (`90 %` hit), SIMD 128 bits
   - **SoC IA Quad-Tile 1 024-MAC INT8** (`soc_ai_chip_quad.v`) : CPU 32-bit + DMA 4 canaux + Double Banque de Poids + **Re-Quantizer matériel INT32→INT8** (Deep MLP 2 couches `64→16→10` bit-exact) + Interruptions `WFI`/`IRQ`/`IRET` + Timer + UART TX
   - **Contrôleur Graphique VGA / Framebuffer matériel** (`vga_framebuffer.v`) : VRAM `16×16`, palette RGB444, `HSYNC`/`VSYNC`, blitter matériel `5×7` + export PPM
   - **Compilateur Mini-C → Assembleur SoC → ROM `.hex`** (`minic_compiler.py` + `soc_compiler.py`)
   - **Accélérateur CNN 2D matériel** (`cnn_conv2d_engine.v`) : `Conv3×3×4 → ReLU → MaxPool 2×2 → FC 36→10` (`396` octets de poids, `4,22M img/s`)
   - **Moteur Transformer Self-Attention & Mini-LLM autorégressif avec KV-Cache matériel** (`transformer_attn_engine.v` + `mini_llm_chip.v`) : génère du texte token par token sur silicium (`58,3M tok/s` en décodage `O(1)` @ `350 MHz`)

## Courbe de performance mesurée (simulation RTL & FPGA 350 MHz)

| Étape | Architecture | Débit / Latence mesurée |
|---|---|---:|
| Neural VM Python | 4 cœurs PyTorch (poids appris) | `~50 ops/s` |
| Neural VM C++ natif | 4 threads `-O3 -march=native` | `7 659 ops/s` (**154×**) |
| Verilog 4 cœurs monocycle | 4 × `cpu32` @ 100 MHz | `0,40 GOPS` (`4,00 IPC`) |
| Verilog 4 cœurs pipelinés + BP | 5 étages + BTB 64 + BP 2 bits (99 %) @ 350 MHz | `1,38 GOPS` (`3,93 IPC`) |
| Verilog 4 cœurs Superscalaires + L1 | Dual-Issue (8 ALU) + L1 (90 % hit) @ 350 MHz | `1,95 GOPS` (`5,58 IPC`) |
| Verilog 4 cœurs SIMD 128 bits | 16 voies 32 bits (`VMAC` / `VDOT`) @ 350 MHz | `9,53 GOPS` (`27,2 ops/cycle`) |
| Verilog NPU Systolic Array 8×8 | 64 MAC + `ReLU` matériel @ 350 MHz | `36,76 GOPS` |
| Verilog NPU Systolic Array 16×16 | 256 MAC + `ReLU` matériel @ 350 MHz | `102,40 GOPS` *(pic `1,02 TOPS` @ 2 GHz)* |
| **Verilog Quad-Tile 1 024-MAC INT8 NPU** | **4 × 16×16 (1 024 MACs) @ 350 MHz** | **`488,0 GOPS` (`0,49 TOPS`)** *(pic **`4,10 TOPS`** @ 2 GHz ASIC)* |
| Deep MLP 2 couches sur SoC Quad-Tile | `64→16 ReLU→10` en Mini-C + Re-Quantizer | `62/64` (`96,9 %`) bit-exact — `15,5M inf/s` |
| Accélérateur CNN 2D matériel | `Conv3×3×4 → MaxPool 2×2 → FC` (`396 B`) | `61/64` (`95,3 %`) bit-exact — `4,22M img/s` |
| Moteur Transformer Self-Attention | `Q×K^T → Softmax Exp LUT → ×V` (8×8) | `64/64` bit-exact (`0,9967` cos vs FP32) — `14,0M têtes/s` |
| **Mini-LLM + KV-Cache matériel** | **Décodeur Transformer causal (`768 B` INT8)** | **`15/15` tokens exacts — `6 cycles/tok` (`58,3M tok/s` @ 350 MHz)** |

## Vérification complète (38/38 checks)

```bash
./run_all_tests.sh
```

Exécute automatiquement :
- **2 compilateurs Python** (`soc_compiler.py` sur 6 firmwares + `minic_compiler.py` sur 2 apps C)
- **25 bancs de test matériels Verilog** (`iverilog` + `vvp`)
- **10 synthèses FPGA Lattice ECP5** (`yosys synth_ecp5`)
- **Neural VM C++ natif 4 threads** (`g++ -O3 -pthread`)

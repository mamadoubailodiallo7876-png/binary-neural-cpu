# Binary Neural CPU, 4-Core Verilog Processor & 16×16 Systolic Array NPU

[![Hardware & Neural CI](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml/badge.svg)](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml)

Projet complet explorant le calcul binaire depuis les réseaux de neurones jusqu'à la conception matérielle synthétisable en Verilog :

1. **IA Arithmétique Binaire 8 bits & 16 bits** — MLP résiduel avec boucle d'auto-amélioration (`98,02 %` exact en 8 bits)
2. **Neural ALU N-bits (8 → 512 bits)** — **1 640 paramètres**, **100,00 % exact** (`1 043/1 043` au stress test) sur `+`, `-`, `×`, `÷`, `%`, `√`, `^` et `powmod`
3. **Neural CPU & Neural Computer 4 cœurs (Python & C++ natif)** — 5 modules neuronaux (Logique, Comparaisons & Tri, Théorie des nombres, Virgule fixe Q16.16 + `sin/cos/exp/ln`, Correction d'erreurs Hamming(7,4)), pile `CALL/RET`, écran virtuel 16×16 et accélération **~154× en C++ natif**
4. **Processeurs Matériels 32 bits & Accélérateurs IA en Verilog** — du cœur RISC monocycle jusqu'au **4 cœurs Pipeliné + Prédicteur 2 bits (99 %)**, **Superscalaire Dual-Issue + Cache L1 (90 % hit)**, **SIMD 128 bits** et **NPU Systolic Array 16×16 (256 MAC)** !

## Courbe de performance mesurée

| Étape | Architecture | Débit mesuré |
|---|---|---:|
| Neural VM Python | 4 cœurs PyTorch (poids appris) | `~50 ops/s` |
| Neural VM C++ natif | 4 threads `-O3 -march=native` (mêmes poids) | `7 659 ops/s` (**154×**) |
| Verilog 4 cœurs monocycle | 4 × `cpu32` @ 100 MHz | `0,40 GOPS` (`4,00 IPC`) |
| Verilog 4 cœurs pipelinés + BP | 5 étages + BTB 64 + prédicteur 2 bits (99 %) @ 350 MHz | `1,38 GOPS` (`3,93 IPC`) |
| Verilog 4 cœurs Superscalaires + L1 | Dual-Issue (8 ALU) + Cache L1 (90 % hit) @ 350 MHz | `1,95 GOPS` (`5,58 IPC`) |
| Verilog 4 cœurs SIMD 128 bits | 16 voies 32 bits (`VMAC` / `VDOT`) @ 350 MHz | `9,53 GOPS` (`27,2 ops/cycle`) |
| Verilog NPU Systolic Array 8×8 | 64 MAC + `ReLU` matériel @ 350 MHz | `36,76 GOPS` (`105 ops/cycle`) |
| **Verilog NPU Systolic Array 16×16** | **256 MAC + `ReLU` matériel @ 350 MHz** | **`102,40 GOPS`** *(pic `179 GOPS` FPGA / `1,02 TOPS` ASIC @ 2 GHz)* |

## Structure du dépôt

```text
binary_ai/
├── dataset.py / model.py / train_self_improve.py / predict.py   # MLP 8 bits auto-améliorant
├── v16/                                                         # MLP 16 bits auto-améliorant
├── neural_alu/                                                  # Neural ALU 8..512 bits (1 640 params, 100% exact)
│   ├── neural_alu.py / neural_alu_nbit.py / neural_alu_extended.py
│   ├── stress_test.py / train_alu.py / predict_alu.py
│   └── best_neural_alu_16bit.pt
├── neural_cpu/                                                  # Neural CPU + Neural Computer 4 cœurs (Python + C++)
│   ├── neural_cpu.py / train_cpu.py / test_cpu.py
│   ├── neural_vm.py / neural_computer.py / neural_graphics.py
│   ├── export_weights_cpp.py / neural_vm_fast.cpp / neural_weights.h
│   └── best_neural_cpu.pt
└── verilog_cpu/                                                 # Designs matériels synthétisables en Verilog
    ├── alu32.v / cpu32.v / multicore_cpu32.v
    ├── cpu32_pipelined.v / cpu32_pipelined_bp.v / multicore_pipelined_cpu32.v
    ├── cpu32_superscalar_l1.v / tb_superscalar_l1.v / tb_superscalar_image.v
    ├── simd_unit128.v / cpu32_simd.v / tb_simd_multicore.v
    ├── npu_systolic_8x8.v / tb_npu_systolic_8x8.v
    └── soc_npu_16x16.v / tb_soc_npu_16x16.v
```

## Exécution rapide

### Python (Neural ALU & Neural Computer)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy

python3 neural_alu/neural_alu_nbit.py --bits 256
python3 neural_cpu/neural_computer.py
python3 neural_cpu/neural_graphics.py
```

### C++ natif (Neural VM 4 cœurs ~154× plus rapide)
```bash
g++ -O3 -march=native -pthread neural_cpu/neural_vm_fast.cpp -o neural_cpu/neural_vm_fast
./neural_cpu/neural_vm_fast
```

### Simulation matérielle Verilog (`iverilog`)
```bash
cd verilog_cpu

# 4 cœurs pipelinés + prédicteur 2 bits
iverilog -g2012 -o multicore_pipe_sim alu32.v cpu32_pipelined_bp.v multicore_pipelined_cpu32.v tb_multicore_pipelined.v && vvp multicore_pipe_sim

# 4 cœurs Superscalaires + Cache L1 + rendu 16x16
iverilog -g2012 -o superscalar_img_sim alu32.v cpu32_superscalar_l1.v tb_superscalar_image.v && vvp superscalar_img_sim

# NPU Systolic Array 16x16 (256 MACs, inférence 2 couches)
iverilog -g2012 -o npu16_sim soc_npu_16x16.v tb_soc_npu_16x16.v && vvp npu16_sim
```

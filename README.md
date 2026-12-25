# Binary Neural CPU, RISC-V RV32IMF, Quad-Tile 1024-MAC AI SoC, 2D CNN & Hardware Mini-LLM

[![Hardware & Neural CI](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml/badge.svg)](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml)

Projet complet de bout en bout explorant le calcul binaire depuis les réseaux de neurones jusqu'à la conception matérielle synthétisable en Verilog (simulée sur `iverilog` et synthétisée sur FPGA Lattice ECP5-85F avec `yosys` — **55/55 vérifications CI PASS**) :

1. **IA Arithmétique Binaire 8 bits & 16 bits** — MLP résiduel auto-améliorant (`98,02 %` exact en 8 bits)
2. **Neural ALU N-bits (8 → 512 bits)** — **1 640 paramètres**, **100,00 % exact** (`1 043/1 043` au stress test) sur `+`, `-`, `×`, `÷`, `%`, `√`, `^` et `powmod`
3. **Neural CPU & Neural Computer 4 cœurs (Python & C++ natif)** — 5 modules neuronaux, pile `CALL/RET`, écran 16×16 et accélération **~154× en C++ natif**
4. **Processeurs Standards RISC-V RV32I / RV32IM / RV32IMF & CPU OS-Grade en Verilog** :
   - **RISC-V RV32IMF** (`riscv_rv32i.v`, `riscv_rv32imf_core.v`, `riscv_rv32im_pipelined.v`, `riscv_rv32im_bp.v`) : ISA officiel 32-bit, extension **M** (`MUL`/`DIV`/`REM`), extension **F** (**FPU IEEE-754 32-bit** `120/120` bit-exact vs x86), pipeline 5 étages avec Forwarding EX/MEM, Load-Use Hazard, et **prédicteur de branchement 2-bit + BTB 64 entrées** (`IPC 0,87`, `-64 %` flushs)
   - **CPU OS-Grade + Mini-OS Multitâche Préemptif** (`cpu32_os_mmu.v`, `tb_mini_os_multitask.v`) : **MMU matérielle 4 pages**, modes **Ring 0 Kernel / Ring 1 User**, pile `CALL`/`RET`/`PUSH`/`POP`, `SYSCALL`/`SYSRET`, protection `PAGE_FAULT`, et ordonnanceur préemptif Timer faisant tourner 2 processus isolés en parallèle
   - **SoC Unifié RISC-V RV32IMF + NPU 1 024-MAC + VGA** (`soc_riscv_ai.v`) et **SoC Flagship Multimodal Mini-C** (`soc_flagship_ai.v`)
   - **Périphériques & Accélérateurs IA Matériels** :
     - **NPU Quad-Tile 1 024-MAC INT8** (`488 GOPS` @ `350 MHz` FPGA / **`4,10 TOPS` crête @ `2 GHz` ASIC**) + **Deep MLP 2 couches** (`64→16→10`) avec Re-Quantizer INT32→INT8
     - **Accélérateur CNN 2D** (`Conv3×3×4 → ReLU → MaxPool 2×2 → FC`, `396` octets, `4,22M img/s`)
     - **Moteur Transformer Self-Attention** (`0,9967` cos vs PyTorch FP32) + **Mini-LLM autorégressif avec KV-Cache matériel $O(1)$** (`6 cycles/tok` = `58,3M tok/s`)
     - **Contrôleur VGA / Framebuffer 16×16**, **SPI Master Mode 0**, **Compilateur Mini-C** (`minic_compiler.py`), **Assembleur RISC-V RV32IMF** (`rv32i_asm.py`)

## Synthèse FPGA Lattice ECP5-85F

Voir le rapport complet généré par `yosys synth_ecp5` dans **[FPGA_SYNTHESIS_REPORT.md](FPGA_SYNTHESIS_REPORT.md)** :
- **15 blocs IP synthétisés** (`mac_pe_int8`, `simd_unit128`, `alu32_fast`, `div32_seq`, `vga_framebuffer`, `conv3x3_pe`, `maxpool2x2_unit`, `dot8_pe`, `exp_lut_unit`, `mmu_unit`, `fpu_mul32`, `fpu_add32`, `riscv_rv32i_alu`, `spi_master`)
- **Occupation totale** : **8 161 / 83 640 LUT4 (`9,76 %`)** et **38 / 156 DSP `MULT18X18D` (`24,36 %`)**

## Vérification complète (55/55 checks)

```bash
./run_all_tests.sh
```

Exécute automatiquement :
- **3 compilateurs/assembleurs Python** (`soc_compiler.py`, `minic_compiler.py`, `rv32i_asm.py`)
- **36 bancs de test matériels Verilog** (`iverilog` + `vvp`)
- **15 synthèses FPGA Lattice ECP5** (`yosys synth_ecp5`)
- **Neural VM C++ natif 4 threads** (`g++ -O3 -pthread`)

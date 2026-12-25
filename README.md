# Binary Neural CPU, RISC-V RV32IMF, Quad-Tile 1024-MAC AI SoC, 2D CNN & Hardware Mini-LLM

[![Hardware & Neural CI](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml/badge.svg)](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml)

Projet complet de bout en bout explorant le calcul binaire depuis les réseaux de neurones jusqu'à la conception matérielle synthétisable en Verilog (simulée sur `iverilog` et synthétisée sur FPGA Lattice ECP5-85F avec `yosys` — **86/86 vérifications CI PASS**) :

1. **IA Arithmétique Binaire 8 bits & 16 bits** — MLP résiduel auto-améliorant (`98,02 %` exact en 8 bits)
2. **Suite EXTREME PROFOND 100 % Neuronale (INT8 / INT16 / FP32 AVX-512BW / Python / HTML5)** — **100,00 % bit-exact** :
   - **Palier Silicium 3/4 — Cœur RV32IMA 100 % Contrôle + Datapath Neuronal INT8 & Physique 1T1R ReRAM/CMOS 130nm** (`neural_silicon/`) : 6 blocs matériels INT8 sans multiplication (`DEC_I8` 4 096/4 096, `BR_I8` 64/64, `FA_I8` 16/16, `BW_I8` 16/16, `MX_I8` 8/8, `DFF_I8` 8/8 — `1 630` paramètres, **0 % float, 0 LUT, 0 overflow**) démarrant le **vrai noyau officiel Linux 6.5.12 + BusyBox** (`7,22 milliards` de passes neuronales, `0` erreur) + modélisation analogique **HfO₂ ReRAM 1T1R + SkyWater 130nm** (KCL, chute IR `0,15 Ω`, bruit thermique `300 K / 358 K` **100 % PASS**, rendement Monte-Carlo `N=200`, netlist SPICE `.sp`, PPA honnête : `46 770` memristors, `210 834` transistors, `0,846 mm²`, `15,62 MHz`, `0,24 mW` — voir [`neural_silicon/SILICON_3_4_REPORT.md`](neural_silicon/SILICON_3_4_REPORT.md))
   - **Boot Officiel Linux 6.5.12 + BusyBox sur SoC Neuronal INT8** (`neural_linux/neural_linux_boot.cpp`) : noyau Linux RV32IMA + `Zicsr` + CLINT + UART 8250 + Syscon (`4,33 s`, `425,6 M` passes neuronales, `0` erreur)
   - **Supercalculateur 65 536 Cœurs (64K-Core) INT8 Sans Multiplication AVX-512BW** (`neural_alu/neural_riscv_65536core.cpp`) : **64 cœurs/registre ZMM (256 cœurs/cycle)**, **ZÉRO multiplication dans tout le réseau**, **65 536/65 536 cœurs RISC-V 100 % neuronaux en parallèle**, **`281,28 MHz` (`281 280 kHz` = `281,28 M instr/s`)** · **`18,482 MILLIARDS de passes neuronales/s` (~18,5 GHz neuronal !)**
   - **GPU 32K UHD (`30720×17280` = 530,84 M px) v8 EXTREME PROFOND INT8 AVX-512BW** (`neural_gpu/neural_gpu_32k_extreme.cpp`) : **4K UHD à `51,12 FPS` (`0,020 s`)**, **8K UHD à `13,18 FPS` (`0,076 s`)**, **16K UHD à `5,35 FPS` (`0,187 s`)**, et **Vraie 32K UHD à `1,35 FPS` (`0,740 s`)** · **`17,93 MILLIARDS de passes/s`** · **`1 592 524 800 / 1 592 524 800` canaux RGB 100 % exacts**
   - **SoC Linux-Ready RISC-V (`RV32IMA + Zicsr + Sv32 + M/S/U + VirtIO`)** (`neural_alu/neural_linux_soc.cpp`) : 3 anneaux de privilège (**M-mode OpenSBI → S-mode Kernel → U-mode `/bin/init`**), **MMU matérielle `Sv32` 2 niveaux** (`satp`, 73 page walks + piège `Page Fault`), **16 Mo DRAM (`0x80000000`)**, **NS16550A UART**, **CLINT**, **VirtIO-Block DMA**, atomiques **`LR.W`/`SC.W`** et syscalls ABI Linux (`SYS_write`/`SYS_exit`) à **`1,06 MHz`**
   - **Ordinateur Fonctionnel NEURAL-OS v1.0 + GPU v5 (`57,1 FPS`)** (`neural_alu/neural_riscv_os_cpu.cpp`) : vrai noyau RISC-V **`RV32IMA + Zicsr + Timer IRQ`** (atomiques `AMOSWAP`/`AMOADD`, `CSRRW`/`ECALL`/`MRET`, ALU intra-mot 16 bits/appel AVX-512) qui boote en **`0,64 ms`** et pilote le **GPU Neuronal v5 AVX-512** (`537,5 M passes/s`, **`57,1 FPS`**) pour afficher le bureau graphique `1280×720` avec terminal UART + viewport 3D en direct
   - **Cellules Logiques Ultra-Compactes FP32, INT16 & INT8 Sans Multiplication** (`train_extreme_cells.py`, `quantize_int16_cells.py`, `train_int8_64wide.py` — **100,00 % exactes**)
   - **SoC & Mini-OS Préemptif 100 % Neuronal** (`neural_alu/neural_os_extreme.cpp`) : **FPU IEEE-754 (`RV32F` : `FADD`/`FSUB`/`FMUL` 21/21 exacts)**, **RAM/SSD ECC Hamming(7,4) neuronal** (`988 params`, **128/128 exact**, guérit 8/8 bit-flips cosmiques), **Carte Réseau CRC-8 neuronale**, **MMU + Timer IRQ** faisant tourner 2 tâches concurrentes
   - **PC Neuronal Unifié Interactif** ([`neural_pc_os.html`](neural_pc_os.html)) : OS + Terminal + Disque Virtuel + CPU 6-ISA + GPU 2D/3D + Carte Son Web Audio + ADC/DAC 12 bits + Perceptron BP
   - **Neural ALU N-bits (8 → 512 bits), Convertisseur Décimal ↔ Binaire, CPU Universel 6-ISA, ADC/DAC 12 bits (`75,39 dB`), Carte Son 3 voix & Micro Anti-Bruit Conv1D (`+9,20 dB`)**
3. **Neural CPU & Neural Computer 4 cœurs (Python & C++ natif)** — 5 modules neuronaux, pile `CALL/RET`, écran 16×16 et accélération **~154× en C++ natif**
4. **Processeurs Standards RISC-V RV32I / RV32IM / RV32IMF & Systèmes Multi-Cœurs en Verilog** :
   - **RISC-V RV32IMF & Dual-Core SMP** (`riscv_rv32i.v`, `riscv_rv32imf_core.v`, `riscv_rv32im_pipelined.v`, `riscv_rv32im_bp.v`, `dual_core_riscv_smp.v`) : ISA officiel 32-bit, **M** (`MUL`/`DIV`/`REM`), **F** (**FPU IEEE-754 32-bit** `120/120` bit-exact), pipeline 5 étages + Forwarding EX/MEM + **BTB 64 / BP 2-bit** (`IPC 0,87`, `-64 %` flushs), et **Dual-Core SMP (`1,98×`)**
   - **Cache L1 Write-Back & Cohérence Dual-Core MESI** (`l1_cache_wb.v`, `dual_core_coherent_l1.v`) : éviction dirty + burst refill (`84,6 %` Hit), protocole snooping `I→E→M→S→I` (`BusRd`/`BusRdX`)
   - **CPU OS-Grade + Mini-OS Multitâche Préemptif** (`cpu32_os_mmu.v`, `tb_mini_os_multitask.v`) : **MMU matérielle 4 pages**, **Ring 0/1**, pile `CALL`/`RET`, `SYSCALL`/`SYSRET`, `PAGE_FAULT`, et 2 processus isolés préemptés par Timer
   - **SoC Unifié RISC-V RV32IMF + NPU 1 024-MAC + VGA** (`soc_riscv_ai.v`) & **SoC Flagship Multimodal Mini-C** (`soc_flagship_ai.v`)
   - **Accélérateurs IA & Périphériques Matériels** : **NPU Quad-Tile 1 024-MAC INT8** (`4,10 TOPS` crête @ `2 GHz` ASIC) + **Deep MLP 2 couches**, **CNN 2D** (`396` octets, `4,22M img/s`), **Transformer Self-Attention + Mini-LLM KV-Cache $O(1)$** (`58,3M tok/s`), **VGA 16×16**, **SPI Master**, **I2C Master**, **Mini-C** & **Assembleur RV32IMF**

![Neural Silicon 3/4 — 1T1R HfO2 ReRAM + SkyWater 130nm Die Floorplan](neural_silicon/neural_silicon_3_4_die.png)

![NEURAL-OS v1.0 Live Desktop — RV32IMA+Zicsr CPU + 100% Neural GPU v5 (57.1 FPS)](neural_gpu/neural_os_desktop.png)

![100% Neural 3D Raytracer GPU v4 EXTREME — 4K UHD AVX-512](neural_gpu/neural_gpu_3d_v4_1080p.png)

![100% Neural SIMD GPU Showcase](neural_gpu/neural_gpu_showcase.png)

![100% Neural Sound Card Waveform](neural_audio/neural_audio_waveform.png)

## Synthèse FPGA Lattice ECP5-85F

Voir le rapport complet généré par `yosys synth_ecp5` dans **[FPGA_SYNTHESIS_REPORT.md](FPGA_SYNTHESIS_REPORT.md)** (**18 blocs IP synthétisés**).

## Vérification complète (86/86 checks)

```bash
./run_all_tests.sh
```

Exécute automatiquement :
- **3 compilateurs/assembleurs Python** (`soc_compiler.py`, `minic_compiler.py`, `rv32i_asm.py`)
- **40 bancs de test matériels Verilog** (`iverilog` + `vvp`)
- **18 synthèses FPGA Lattice ECP5** (`yosys synth_ecp5`)
- **Neural VM C++ natif**, **CPU RISC-V 64 cœurs / 65 536 cœurs INT8 AVX-512BW**, **GPU 32K UHD**, **Linux 6.5.12 + BusyBox**, **Palier Silicium 3/4 (ReRAM/SPICE/Monte-Carlo + boot Linux 100 % contrôle/datapath INT8)**, **SoC/OS Neuronal RV32IMF (FPU + ECC + Net + MMU)** & **Perceptron BP INT8**
- **7 vérifications neuronales** (`verify_neural_circuits.py` : Décimal ↔ Binaire, RV32IMF / MESI / MMU / CRC-8, CPU RISC-V RV32IM, CPU Universel 6-ISA, SAR-ADC/DAC 12 bits, Carte Son WAV, et **Micro Anti-Bruit IA**)

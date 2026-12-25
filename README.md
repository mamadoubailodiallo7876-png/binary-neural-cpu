# Binary Neural CPU, RISC-V RV32IMF, Quad-Tile 1024-MAC AI SoC, 2D CNN & Hardware Mini-LLM

[![Hardware & Neural CI](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml/badge.svg)](https://github.com/mamadoubailodiallo7876-png/binary-neural-cpu/actions/workflows/ci.yml)

Projet complet de bout en bout explorant le calcul binaire depuis les réseaux de neurones jusqu'à la conception matérielle synthétisable en Verilog (simulée sur `iverilog` et synthétisée sur FPGA Lattice ECP5-85F avec `yosys` — **71/71 vérifications CI PASS**) :

1. **IA Arithmétique Binaire 8 bits & 16 bits** — MLP résiduel auto-améliorant (`98,02 %` exact en 8 bits)
2. **Neural ALU N-bits (8 → 512 bits), Circuits Électroniques, CPU 6-ISA, GPU 2D/3D HD, ADC/DAC, Carte Son & Micro Anti-Bruit 100 % Neuronaux** — **100,00 % bit-exact** :
   - **Neural ALU** (`neural_alu_nbit.py`, **1 640 params**, `1 043/1 043` sur `+`, `-`, `×`, `÷`, `%`, `√`, `^`, `powmod`)
   - **Convertisseur Décimal ↔ Binaire** (`neural_bcd_converter.py`, **296 params**, Double Dabble neuronal **8 → 512 bits**)
   - **Suite Circuits Électroniques** (`neural_circuit_blocks.py`, **2 048 params**) : **Décodeur RISC-V RV32I/M/F** (`45/45` instructions, `187/187` sur les 4 vrais binaires), **FSM Cache MESI** (`24/24`), **MMU Ring 0/1** (`32/32`) et **CRC-8** (`50/50`)
   - **CPU RISC-V RV32IM 100 % Neuronal** (`neural_riscv_cpu.py`, **2 332 params**) : exécute les vrais binaires [`rv32i_fib.s`](verilog_cpu/rv32i_fib.s) (`fib(10)=55`, UART `"RV32I OK\n"`) **et** [`rv32im_math.s`](verilog_cpu/rv32im_math.s) (`25` premiers via `REM`, `10!=3 628 800` via `MUL`, `-100/7=-14` via `DIV`, `42/0=-1`, UART `"RV32IM OK\n"`) sur **488 843 passes neuronales**
   - **CPU Universel 6-ISA 100 % Neuronal** (`neural_universal_cpu.py`, **3 710 params**) : exécute du vrai code machine de **6 architectures** sur le même cœur neuronal (`RISC-V RV32IM`, `Microchip PIC16F`, `AVR / Arduino`, `MOS 6502`, `MIPS32`, `ARM Thumb-1`)
   - **GPU SIMD 2D & Raytracer 3D HD 720p 100 % Neuronal C++ `-O3` 4 threads** (`neural_gpu/`, **244 params**) : **133 FPS** en 64×64 (`12 288/12 288` px), **7,7 FPS** en Raytracing 3D 128×128 (`16 384/16 384` px), et **HD 720p natif (`1280×720` = `921 600/921 600` px)** sur **485,9 M passes neuronales** en **7,33 s** (**66,3 M passes/s**)
   - **Convertisseur Analogique ↔ Numérique 12 bits** (`neural_alu/neural_adc_dac.py`, **16 params**) : **SAR-ADC & DAC R-2R 12 bits**, **4 096/4 096 niveaux exacts (0 LSB)**, **SQNR = 75,39 dB**
   - **Carte Son & Micro Anti-Bruit 100 % Neuronaux** (`neural_audio/`) : synthétiseur 3 voix (`3 029 params`, `38,16 dB SNR`, [`neural_synth_melody.wav`](neural_audio/neural_synth_melody.wav)) + débruiteur micro Conv1D dilaté (`689 params`, **`+9,20 dB` de gain SNR**, **96× temps réel**)
3. **Neural CPU & Neural Computer 4 cœurs (Python & C++ natif)** — 5 modules neuronaux, pile `CALL/RET`, écran 16×16 et accélération **~154× en C++ natif**
4. **Processeurs Standards RISC-V RV32I / RV32IM / RV32IMF & Systèmes Multi-Cœurs en Verilog** :
   - **RISC-V RV32IMF & Dual-Core SMP** (`riscv_rv32i.v`, `riscv_rv32imf_core.v`, `riscv_rv32im_pipelined.v`, `riscv_rv32im_bp.v`, `dual_core_riscv_smp.v`) : ISA officiel 32-bit, **M** (`MUL`/`DIV`/`REM`), **F** (**FPU IEEE-754 32-bit** `120/120` bit-exact), pipeline 5 étages + Forwarding EX/MEM + **BTB 64 / BP 2-bit** (`IPC 0,87`, `-64 %` flushs), et **Dual-Core SMP (`1,98×`)**
   - **Cache L1 Write-Back & Cohérence Dual-Core MESI** (`l1_cache_wb.v`, `dual_core_coherent_l1.v`) : éviction dirty + burst refill (`84,6 %` Hit), protocole snooping `I→E→M→S→I` (`BusRd`/`BusRdX`)
   - **CPU OS-Grade + Mini-OS Multitâche Préemptif** (`cpu32_os_mmu.v`, `tb_mini_os_multitask.v`) : **MMU matérielle 4 pages**, **Ring 0/1**, pile `CALL`/`RET`, `SYSCALL`/`SYSRET`, `PAGE_FAULT`, et 2 processus isolés préemptés par Timer
   - **SoC Unifié RISC-V RV32IMF + NPU 1 024-MAC + VGA** (`soc_riscv_ai.v`) & **SoC Flagship Multimodal Mini-C** (`soc_flagship_ai.v`)
   - **Accélérateurs IA & Périphériques Matériels** : **NPU Quad-Tile 1 024-MAC INT8** (`4,10 TOPS` crête @ `2 GHz` ASIC) + **Deep MLP 2 couches**, **CNN 2D** (`396` octets, `4,22M img/s`), **Transformer Self-Attention + Mini-LLM KV-Cache $O(1)$** (`58,3M tok/s`), **VGA 16×16**, **SPI Master**, **I2C Master**, **Mini-C** & **Assembleur RV32IMF**

![100% Neural 3D Raytracer GPU — Native HD 720p](neural_gpu/neural_gpu_3d_hd.png)

![100% Neural SIMD GPU Showcase](neural_gpu/neural_gpu_showcase.png)

![100% Neural Sound Card Waveform](neural_audio/neural_audio_waveform.png)

## Synthèse FPGA Lattice ECP5-85F

Voir le rapport complet généré par `yosys synth_ecp5` dans **[FPGA_SYNTHESIS_REPORT.md](FPGA_SYNTHESIS_REPORT.md)** (**18 blocs IP synthétisés**).

## Vérification complète (71/71 checks)

```bash
./run_all_tests.sh
```

Exécute automatiquement :
- **3 compilateurs/assembleurs Python** (`soc_compiler.py`, `minic_compiler.py`, `rv32i_asm.py`)
- **40 bancs de test matériels Verilog** (`iverilog` + `vvp`)
- **18 synthèses FPGA Lattice ECP5** (`yosys synth_ecp5`)
- **Neural VM C++ natif**, **GPU SIMD 2D C++** & **Raytracer 3D C++** 4 threads (`g++ -O3 -pthread`)
- **7 vérifications neuronales** (`verify_neural_circuits.py` : Décimal ↔ Binaire, RV32IMF / MESI / MMU / CRC-8, CPU RISC-V RV32IM, CPU Universel 6-ISA, SAR-ADC/DAC 12 bits, Carte Son WAV, et **Micro Anti-Bruit IA**)

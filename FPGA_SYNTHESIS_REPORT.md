# Rapport de Synthèse FPGA — Lattice ECP5-85F (Yosys)

Synthèse matérielle réelle exécutée via `yosys synth_ecp5` sur les **15 blocs IP** du projet **Binary Neural CPU**, comparée aux ressources d'un FPGA physique **Lattice ECP5-85F** (`83 640 LUT4`, `156 DSP MULT18X18D`).

| Module Verilog | Fichier | Rôle | Cellules | LUT4 | Flip-Flops | CCU2C | DSP (`MULT18X18D`) | % LUT ECP5-85F |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `mac_pe` | `npu_systolic_8x8.v` | PE MAC INT16->INT32 (NPU 8x8 / 16x16) | 146 | 65 | 64 | 16 | 1 | 0.08% |
| `mac_pe_int8` | `npu_quad_tile_int8.v` | PE MAC INT8->INT32 (Quad-Tile 1024-MAC NPU) | 114 | 49 | 48 | 16 | 1 | 0.06% |
| `simd_unit128` | `simd_unit128.v` | Unité SIMD 128-bit (4 voies 32-bit VMAC/VDOT) | 1,644 | 1,051 | 0 | 264 | 12 | 1.26% |
| `alu32_fast` | `alu32_fast.v` | ALU 32-bit optimisée FPGA (sans diviseur comb.) | 1,519 | 918 | 0 | 46 | 3 | 1.10% |
| `div32_seq` | `div32_seq.v` | Diviseur / Modulo séquentiel 32-bit (32 cycles) | 343 | 155 | 168 | 20 | 0 | 0.19% |
| `vga_framebuffer` | `vga_framebuffer.v` | Contrôleur Graphique VGA 16x16 + Blitter 5x7 | 4,369 | 2,194 | 1,035 | 16 | 0 | 2.62% |
| `conv3x3_pe` | `cnn_conv2d_engine.v` | Noyau Convolution 2D 3x3 (9 MAC INT8 + ReLU) | 679 | 436 | 8 | 20 | 9 | 0.52% |
| `maxpool2x2_unit` | `cnn_conv2d_engine.v` | Unité Max-Pooling 2x2 INT8 | 42 | 29 | 0 | 12 | 0 | 0.03% |
| `dot8_pe` | `transformer_attn_engine.v` | Produit scalaire 8-MAC INT8 (Transformer Q*K^T) | 556 | 333 | 23 | 12 | 8 | 0.40% |
| `exp_lut_unit` | `transformer_attn_engine.v` | Table matérielle exp(-x/4) Softmax sans flottant | 8 | 8 | 0 | 0 | 0 | 0.01% |
| `mmu_unit` | `cpu32_os_mmu.v` | MMU matérielle 4 pages + Protection Ring 0/1 | 37 | 23 | 0 | 0 | 0 | 0.03% |
| `fpu_mul32` | `fpu_ieee754.v` | Multiplieur IEEE-754 FP32 (24x24 + RNE) | 330 | 197 | 0 | 71 | 4 | 0.24% |
| `fpu_add32` | `fpu_ieee754.v` | Additionneur/Soustracteur IEEE-754 FP32 (+ RNE) | 1,814 | 1,123 | 0 | 184 | 0 | 1.34% |
| `riscv_rv32i_alu` | `riscv_rv32i.v` | ALU officielle RISC-V RV32I (10 opérations) | 2,711 | 1,508 | 0 | 64 | 0 | 1.80% |
| `spi_master` | `spi_master.v` | Contrôleur SPI Master Mode 0 (4 fils full-duplex) | 139 | 72 | 36 | 0 | 0 | 0.09% |
| `l1_cache_wb` | `l1_cache_wb.v` | Contrôleur Cache L1 Write-Back (16x4 mots + Dirty) | 14,921 | 8,621 | 2,403 | 80 | 0 | 10.31% |
| `mesi_fsm_unit` | `dual_core_coherent_l1.v` | Machine à états MESI (Cohérence Dual-Core) | 37 | 21 | 0 | 0 | 0 | 0.03% |
| `i2c_master` | `i2c_master.v` | Contrôleur I2C Master 2 fils (START/ADDR/ACK/STOP) | 144 | 81 | 36 | 0 | 0 | 0.10% |
| **TOTAL (15 blocs)** | — | **Somme des 15 blocs IP** | **29,553** | **16,884** | **3,821** | — | **38** | **20.19%** |

## Analyse matérielle
- **Occupation totale sur Lattice ECP5-85F** : **16,884 / 83,640 LUT4 (20.19 %)** et **38 / 156 DSP MULT18X18D (24.36 %)**.
- Tous les 15 blocs IP synthétisent proprement en portes logiques ECP5 réelles (`LUT4`, `TRELLIS_FF`, `CCU2C`, `MULT18X18D`) sans aucune primitive non synthétisable.
- Le bloc `mac_pe_int8` (base du NPU Quad-Tile 1 024-MAC) ne consomme qu'**un seul DSP `MULT18X18D`** (ou quelques dizaines de LUTs), ce qui permet de dimensionner facilement des matrices systoliques `8×8` à `16×16` sur un FPGA ECP5-85F physique (et `4×16×16` sur un FPGA Ultrascale+ / ASIC).

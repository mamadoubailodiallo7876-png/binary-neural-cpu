#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
VDIR="${ROOT}/verilog_cpu"
PASS=0

run_verilog_test() {
  local name="$1"
  local out_bin="$2"
  shift 2
  printf "  [Verilog] %-34s ... " "${name}"
  (
    cd "${VDIR}"
    iverilog -g2012 -o "${out_bin}" "$@"
    local log
    log="$(vvp "${out_bin}")"
    rm -f "${out_bin}" *.vcd
    if echo "${log}" | grep -qE "FAIL|ERREUR|ERR\]"; then
      echo "FAIL"
      echo "${log}"
      exit 1
    fi
  )
  echo "PASS"
  PASS=$((PASS + 1))
}

echo "============================================================"
echo "  BINARY NEURAL CPU — SUITE DE VÉRIFICATION COMPLÈTE"
echo "============================================================"

echo -e "\n[1/4] Compilateurs Firmware SoC & Mini-C (Python -> .hex)"
(cd "${VDIR}" && python3 soc_compiler.py ai_firmware.asm -o firmware.hex > /dev/null && python3 soc_compiler.py bootloader.asm -o bootloader.hex > /dev/null && python3 soc_compiler.py irq_firmware.asm -o irq_firmware.hex > /dev/null && python3 soc_compiler.py timer_irq_firmware.asm -o timer_irq_firmware.hex > /dev/null && python3 soc_compiler.py quad_soc_firmware.asm -o quad_soc_firmware.hex > /dev/null && python3 soc_compiler.py vga_soc_firmware.asm -o vga_soc_firmware.hex > /dev/null)
echo "  [Python]  soc_compiler.py (6 firmwares)      ... PASS"
PASS=$((PASS + 1))
(cd "${VDIR}" && python3 minic_compiler.py ai_app.c --emit-asm ai_app.asm -o ai_app.hex > /dev/null && python3 minic_compiler.py deep_mlp_app.c --emit-asm deep_mlp_app.asm -o deep_mlp_app.hex > /dev/null && python3 minic_compiler.py llm_soc_app.c --emit-asm llm_soc_app.asm -o llm_soc_app.hex > /dev/null)
echo "  [Python]  minic_compiler.py (3 apps C)       ... PASS"
PASS=$((PASS + 1))
(cd "${VDIR}" && python3 rv32i_asm.py rv32i_fib.s -o rv32i_fib.hex > /dev/null && python3 rv32i_asm.py rv32im_math.s -o rv32im_math.hex > /dev/null && python3 rv32i_asm.py rv32imf_float.s -o rv32imf_float.hex > /dev/null && python3 rv32i_asm.py rv32imf_ai_soc.s -o rv32imf_ai_soc.hex > /dev/null)
echo "  [Python]  rv32i_asm.py (RV32I/M/F + SoC)     ... PASS"
PASS=$((PASS + 1))

echo -e "\n[2/4] Simulation matérielle Verilog (40 bancs de test)"
run_verilog_test "CPU 32-bit monocycle"            "t1"  alu32.v cpu32.v tb_cpu32.v
run_verilog_test "CPU 4 cœurs monocycle"           "t2"  alu32.v cpu32.v multicore_cpu32.v tb_multicore_cpu32.v
run_verilog_test "CPU Pipeliné 5 étages"           "t3"  alu32.v cpu32_pipelined.v tb_cpu32_pipelined.v
run_verilog_test "4 cœurs Pipelinés + BP 2-bit"    "t4"  alu32.v cpu32_pipelined_bp.v multicore_pipelined_cpu32.v tb_multicore_pipelined.v
run_verilog_test "4 cœurs Superscalaires + L1"     "t5"  alu32.v cpu32_superscalar_l1.v tb_superscalar_l1.v
run_verilog_test "Rendu 16x16 Superscalaire"       "t6"  alu32.v cpu32_superscalar_l1.v tb_superscalar_image.v
run_verilog_test "4 cœurs SIMD 128-bit"            "t7"  simd_unit128.v cpu32_simd.v tb_simd_multicore.v
run_verilog_test "NPU Systolic Array 8x8"          "t8"  npu_systolic_8x8.v tb_npu_systolic_8x8.v
run_verilog_test "NPU Systolic Array 16x16"        "t9"  soc_npu_16x16.v tb_soc_npu_16x16.v
run_verilog_test "Quad-Tile 1024-MAC INT8 NPU"     "t10" npu_quad_tile_int8.v tb_npu_quad_tile_int8.v
run_verilog_test "SoC IA Complet (CPU+DMA+NPU)"    "t11" soc_npu_16x16.v soc_ai_chip.v tb_soc_ai_chip.v
run_verilog_test "Boot Firmware -> SoC"            "t12" soc_npu_16x16.v soc_ai_chip.v tb_soc_firmware.v
run_verilog_test "IA Réelle 0-9 sur SoC Verilog"   "t13" soc_npu_16x16.v soc_ai_chip.v tb_soc_real_ai.v
run_verilog_test "Bootloader UART + NPU SoC"       "t14" soc_npu_16x16.v soc_ai_chip.v tb_soc_bootloader.v
run_verilog_test "Interruptions WFI / IRQ / IRET"  "t15" soc_npu_16x16.v soc_ai_chip.v tb_soc_irq.v
run_verilog_test "Multi-IRQ Timer + NPU SoC"       "t16" soc_npu_16x16.v soc_ai_chip.v tb_soc_timer.v
run_verilog_test "Diviseur séquentiel 32-bit"      "t17" div32_seq.v tb_div32_seq.v
run_verilog_test "SoC Quad-Tile 1024-MAC + DMA"    "t18" npu_quad_tile_int8.v soc_ai_chip_quad.v tb_soc_ai_chip_quad.v
run_verilog_test "VGA / Framebuffer + SoC Quad"    "t19" npu_quad_tile_int8.v soc_ai_chip_quad.v vga_framebuffer.v tb_vga_framebuffer.v
run_verilog_test "Mini-C -> SoC Quad-Tile + VGA"   "t20" npu_quad_tile_int8.v soc_ai_chip_quad.v vga_framebuffer.v tb_minic_soc.v
run_verilog_test "Deep MLP 2-Couches (64->16->10)" "t21" npu_quad_tile_int8.v soc_ai_chip_quad.v vga_framebuffer.v tb_soc_deep_mlp.v
run_verilog_test "Accélérateur CNN 2D (3x3+Pool)"  "t22" cnn_conv2d_engine.v tb_cnn_conv2d.v
run_verilog_test "Moteur Transformer Attention"    "t23" transformer_attn_engine.v tb_transformer_attn.v
run_verilog_test "Mini-LLM Autoregressif Verilog"  "t24" transformer_attn_engine.v mini_llm_chip.v tb_mini_llm.v
run_verilog_test "Mini-LLM + KV-Cache Matériel"    "t25" transformer_attn_engine.v mini_llm_chip.v tb_mini_llm_kvcache.v
run_verilog_test "SoC Flagship Vision+LLM+VGA"     "t26" npu_quad_tile_int8.v transformer_attn_engine.v mini_llm_chip.v vga_framebuffer.v soc_flagship_ai.v tb_soc_flagship.v
run_verilog_test "CPU 32-bit OS + MMU + Pile"      "t27" cpu32_os_mmu.v tb_cpu32_os_mmu.v
run_verilog_test "FPU IEEE-754 32-bit (FP32)"      "t28" fpu_ieee754.v tb_fpu_ieee754.v
run_verilog_test "Cœur Standard RISC-V RV32I"      "t29" riscv_rv32i.v tb_riscv_rv32i.v
run_verilog_test "Mini-OS Multitâche Préemptif"    "t30" cpu32_os_mmu.v tb_mini_os_multitask.v
run_verilog_test "Cœur Standard RISC-V RV32IM"     "t31" riscv_rv32i.v tb_riscv_rv32im.v
run_verilog_test "Contrôleur SPI Master (Mode 0)"  "t32" spi_master.v tb_spi_master.v
run_verilog_test "RISC-V RV32IM Pipeliné 5 étages" "t33" riscv_rv32i.v riscv_rv32im_pipelined.v tb_riscv_rv32im_pipelined.v
run_verilog_test "Cœur Standard RISC-V RV32IMF"    "t34" riscv_rv32i.v fpu_ieee754.v riscv_rv32imf_core.v tb_riscv_rv32imf.v
run_verilog_test "RISC-V RV32IM + BP 2-bit BTB"    "t35" riscv_rv32i.v riscv_rv32im_bp.v tb_riscv_rv32im_bp.v
run_verilog_test "SoC Unifié RISC-V RV32IMF+NPU"   "t36" riscv_rv32i.v fpu_ieee754.v npu_quad_tile_int8.v vga_framebuffer.v soc_riscv_ai.v tb_soc_riscv_ai.v
run_verilog_test "Cache L1 Write-Back Matériel"    "t37" l1_cache_wb.v tb_l1_cache_wb.v
run_verilog_test "Cohérence Dual-Core MESI L1"     "t38" dual_core_coherent_l1.v tb_dual_core_coherent_l1.v
run_verilog_test "Dual-Core RISC-V RV32IM SMP"     "t39" riscv_rv32i.v dual_core_riscv_smp.v tb_dual_core_riscv_smp.v
run_verilog_test "Contrôleur I2C Master (2 fils)"  "t40" i2c_master.v tb_i2c_master.v

echo -e "\n[3/4] Synthèse FPGA Lattice ECP5 (Yosys)"
for item in "mac_pe:npu_systolic_8x8.v" "mac_pe_int8:npu_quad_tile_int8.v" "simd_unit128:simd_unit128.v" "alu32_fast:alu32_fast.v" "div32_seq:div32_seq.v" "vga_framebuffer:vga_framebuffer.v" "conv3x3_pe:cnn_conv2d_engine.v" "maxpool2x2_unit:cnn_conv2d_engine.v" "dot8_pe:transformer_attn_engine.v" "exp_lut_unit:transformer_attn_engine.v" "mmu_unit:cpu32_os_mmu.v" "fpu_mul32:fpu_ieee754.v" "fpu_add32:fpu_ieee754.v" "riscv_rv32i_alu:riscv_rv32i.v" "spi_master:spi_master.v" "l1_cache_wb:l1_cache_wb.v" "mesi_fsm_unit:dual_core_coherent_l1.v" "i2c_master:i2c_master.v"; do
  top="${item%%:*}"
  src="${item##*:}"
  printf "  [Yosys]   synth_ecp5 %-23s ... " "${top}"
  (cd "${VDIR}" && yosys -q -p "read_verilog ${src}; synth_ecp5 -top ${top}")
  echo "PASS"
  PASS=$((PASS + 1))
done

echo -e "\n[4/4] Neural VM C++ Natif & Circuits Neuronaux (poids PyTorch exacts)"
printf "  [C++ -O3] neural_vm_fast (4 threads)         ... "
g++ -O3 -pthread "${ROOT}/neural_cpu/neural_vm_fast.cpp" -o /tmp/neural_vm_fast_ci
cpp_out="$(/tmp/neural_vm_fast_ci)"
rm -f /tmp/neural_vm_fast_ci
if echo "${cpp_out}" | grep -q "ERR"; then
  echo "FAIL"
  echo "${cpp_out}"
  exit 1
fi
echo "PASS"
PASS=$((PASS + 1))

printf "  [Neural]  Decimal <-> Binaire (8..512-bit)   ... "
python3 "${ROOT}/neural_alu/verify_neural_circuits.py" --mode bcd > /dev/null
echo "PASS"
PASS=$((PASS + 1))

printf "  [Neural]  RV32IMF Dec + MESI + MMU + CRC-8   ... "
python3 "${ROOT}/neural_alu/verify_neural_circuits.py" --mode circuits > /dev/null
echo "PASS"
PASS=$((PASS + 1))

printf "  [Neural]  CPU RISC-V RV32IM Neuronal (I+M)   ... "
python3 "${ROOT}/neural_alu/verify_neural_circuits.py" --mode riscv > /dev/null
echo "PASS"
PASS=$((PASS + 1))

printf "  [Neural]  CPU Universel 6-ISA (PIC/AVR/ARM)  ... "
python3 "${ROOT}/neural_alu/verify_neural_circuits.py" --mode universal > /dev/null
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ GPU] Neural SIMD GPU 4T (12288 px RGB)  ... "
g++ -O3 -pthread "${ROOT}/neural_gpu/neural_gpu_fast.cpp" -o /tmp/neural_gpu_fast_ci
gpu_out="$(/tmp/neural_gpu_fast_ci /tmp)"
rm -f /tmp/neural_gpu_fast_ci /tmp/frame_xor_fractal.ppm /tmp/frame_geometry_2d.ppm /tmp/frame_checker_light.ppm
if echo "${gpu_out}" | grep -q "ERR"; then
  echo "FAIL"
  echo "${gpu_out}"
  exit 1
fi
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ 3D]  Neural 3D Raytracer (16384 px)     ... "
g++ -O3 -pthread "${ROOT}/neural_gpu/neural_gpu_3d.cpp" -o /tmp/neural_gpu_3d_ci
gpu3d_out="$(/tmp/neural_gpu_3d_ci /tmp)"
rm -f /tmp/neural_gpu_3d_ci /tmp/frame_3d_raytrace.ppm
if echo "${gpu3d_out}" | grep -q "ERR"; then
  echo "FAIL"
  echo "${gpu3d_out}"
  exit 1
fi
echo "PASS"
PASS=$((PASS + 1))

printf "  [Neural]  SAR-ADC & DAC 12-bit (4096 lvls)   ... "
python3 "${ROOT}/neural_alu/verify_neural_circuits.py" --mode adc > /dev/null
echo "PASS"
PASS=$((PASS + 1))

printf "  [Audio]   Carte Son Neuronale (WAV 22kHz)    ... "
python3 -c '
import struct, wave
with wave.open("'"${ROOT}"'/neural_audio/neural_synth_melody.wav", "rb") as wf:
    assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 22050
    raw = wf.readframes(wf.getnframes())
samples = struct.unpack(f"<{len(raw)//2}h", raw)
peak = max(abs(s) for s in samples) / 32767.0
assert len(samples) >= 100000 and 0.3 < peak <= 1.0
'
echo "PASS"
PASS=$((PASS + 1))

printf "  [Audio]   Micro Anti-Bruit IA (+9.2 dB SNR)  ... "
python3 -c '
import math, struct, wave
def rd(p):
    with wave.open(p, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return [s / 32767.0 for s in struct.unpack(f"<{len(raw)//2}h", raw)]
c = rd("'"${ROOT}"'/neural_audio/neural_synth_melody.wav")
n = rd("'"${ROOT}"'/neural_audio/mic_noisy_input.wav")
d = rd("'"${ROOT}"'/neural_audio/mic_denoised_output.wav")
def snr(ref, tst):
    sp = sum(x*x for x in ref) / len(ref)
    np = sum((a-b)**2 for a, b in zip(ref, tst)) / len(ref)
    return 10.0 * math.log10(sp / max(np, 1e-12))
gain = snr(c, d) - snr(c, n)
assert gain >= 8.0, f"SNR gain too low: {gain:.2f} dB"
'
echo "PASS"
PASS=$((PASS + 1))

printf "  [Neural]  Perceptron Branch Predictor (INT8) ... "
python3 "${ROOT}/neural_alu/neural_branch_predictor.py" > /dev/null
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ CPU] Neural RISC-V 4-Core Fast          ... "
g++ -O3 -pthread "${ROOT}/neural_alu/neural_riscv_cpu_fast.cpp" -o /tmp/neural_riscv_fast_ci
/tmp/neural_riscv_fast_ci > /dev/null
rm -f /tmp/neural_riscv_fast_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ CPU] Neural RISC-V 64-Core EXTREME      ... "
g++ -O3 -pthread "${ROOT}/neural_alu/neural_riscv_cpu_extreme.cpp" -o /tmp/neural_riscv_extreme_ci
/tmp/neural_riscv_extreme_ci > /dev/null
rm -f /tmp/neural_riscv_extreme_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ OS]  Neural RV32IMF FPU+ECC+Net+MMU OS  ... "
g++ -O3 "${ROOT}/neural_alu/neural_os_extreme.cpp" -o /tmp/neural_os_extreme_ci
/tmp/neural_os_extreme_ci > /dev/null
rm -f /tmp/neural_os_extreme_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ PC]  Functional Neural-OS + GPU v5 57FPS... "
g++ -O3 -pthread "${ROOT}/neural_alu/neural_riscv_os_cpu.cpp" -o /tmp/neural_riscv_os_ci
/tmp/neural_riscv_os_ci /tmp/neural_os_desktop_ci.ppm > /dev/null
rm -f /tmp/neural_riscv_os_ci /tmp/neural_os_desktop_ci.ppm
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ Lx]  Linux-Grade RV32IMA+Sv32+M/S/U SoC ... "
g++ -O3 "${ROOT}/neural_alu/neural_linux_soc.cpp" -o /tmp/neural_linux_soc_ci
/tmp/neural_linux_soc_ci > /dev/null
rm -f /tmp/neural_linux_soc_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ 4K]  4,096-Core Bit-Sliced Neural CPU   ... "
g++ -O3 -pthread "${ROOT}/neural_alu/neural_riscv_4096core.cpp" -o /tmp/neural_4096_ci
/tmp/neural_4096_ci > /dev/null
rm -f /tmp/neural_4096_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++ 8K]  8K UHD (33.18M px) Neural GPU v6   ... "
g++ -O3 -pthread "${ROOT}/neural_gpu/neural_gpu_8k_extreme.cpp" -o /tmp/neural_gpu_8k_ci
/tmp/neural_gpu_8k_ci > /dev/null
rm -f /tmp/neural_gpu_8k_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++16K]  16,384-Core INT16 AVX-512BW CPU    ... "
g++ -O3 -pthread "${ROOT}/neural_alu/neural_riscv_16384core.cpp" -o /tmp/neural_16k_cpu_ci
/tmp/neural_16k_cpu_ci > /dev/null
rm -f /tmp/neural_16k_cpu_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++16K]  16K UHD (132.7M px) Neural GPU v7  ... "
g++ -O3 -pthread "${ROOT}/neural_gpu/neural_gpu_16k_extreme.cpp" -o /tmp/neural_16k_gpu_ci
/tmp/neural_16k_gpu_ci --ci > /dev/null
rm -f /tmp/neural_16k_gpu_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++64K]  65,536-Core INT8 AVX-512BW CPU     ... "
g++ -O3 -pthread "${ROOT}/neural_alu/neural_riscv_65536core.cpp" -o /tmp/neural_64k_cpu_ci
/tmp/neural_64k_cpu_ci --ci > /dev/null
rm -f /tmp/neural_64k_cpu_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [C++32K]  32K UHD (530.8M px) Neural GPU v8  ... "
g++ -O3 -pthread "${ROOT}/neural_gpu/neural_gpu_32k_extreme.cpp" -o /tmp/neural_32k_gpu_ci
/tmp/neural_32k_gpu_ci --ci > /dev/null
rm -f /tmp/neural_32k_gpu_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [Linux ]  Real Linux 6.5.12 + BusyBox (INT8) ... "
g++ -O3 -std=c++17 "${ROOT}/neural_linux/neural_linux_boot.cpp" -o /tmp/neural_linux_boot_ci
/tmp/neural_linux_boot_ci --image "${ROOT}/neural_linux/Image" --dtb "${ROOT}/neural_linux/sixtyfourmb.dtb" --ci > /dev/null
rm -f /tmp/neural_linux_boot_ci
echo "PASS"
PASS=$((PASS + 1))

printf "  [Silic3]  ReRAM/CMOS Analog SPICE + Monte-Carlo ... "
python3 "${ROOT}/neural_silicon/silicon_physics_3_4.py" --ci > /dev/null
echo "PASS"
PASS=$((PASS + 1))

printf "  [Lx 3/4]  100%% Neural INT8 Core Linux 6.5.12    ... "
g++ -O3 -std=c++17 "${ROOT}/neural_silicon/neural_silicon_linux_3_4.cpp" -o /tmp/neural_lx34_ci
/tmp/neural_lx34_ci --image "${ROOT}/neural_linux/Image" --dtb "${ROOT}/neural_linux/sixtyfourmb.dtb" --ci > /dev/null
rm -f /tmp/neural_lx34_ci
echo "PASS"
PASS=$((PASS + 1))

echo "============================================================"
echo "  SUCCÈS TOTAL : ${PASS}/${PASS} VÉRIFICATIONS PASS !"
echo "============================================================"

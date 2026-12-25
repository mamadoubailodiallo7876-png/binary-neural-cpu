#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${DIR}"

run_synth() {
  local label="$1"
  local files="$2"
  local top="$3"
  echo "============================================================"
  echo "SYNTHÈSE FPGA (Lattice ECP5) : ${label} (top=${top})"
  echo "============================================================"
  yosys -p "read_verilog ${files}; synth_ecp5 -top ${top}; stat" 2>&1 \
    | awk '/=== .* ===/{flag=1} /End of script/{flag=0} flag' \
    | grep -E "===|Number of cells:|LUT4|TRELLIS_FF|MULT18X18D|CCU2C|DP16KD|TRELLIS_DPR16X4" || true
}

run_synth "1x MAC Processing Element" "npu_systolic_8x8.v" "mac_pe"
run_synth "Unité SIMD 128-bit (4 voies)" "simd_unit128.v" "simd_unit128"
run_synth "NPU Systolic Array 8x8 (64 MAC)" "npu_systolic_8x8.v" "npu_systolic_8x8"
run_synth "NPU Systolic Array 16x16 (256 MAC)" "soc_npu_16x16.v" "npu_systolic_16x16"

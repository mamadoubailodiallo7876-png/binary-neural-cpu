`timescale 1ns/1ps
// Boots the complete AI SoC directly from compiled binary firmware.hex via $readmemh!
module tb_soc_firmware;
    reg clk = 0;
    reg rst = 1;
    wire cpu_halted, npu_busy, npu_done;
    wire [31:0] total_cycles, cpu_r0, cpu_r1, cpu_r2, npu_argmax_class;
    wire signed [31:0] npu_argmax_val;

    always #1.43 clk = ~clk; // 350 MHz

    soc_ai_chip dut (
        .clk(clk), .rst(rst),
        .cpu_halted(cpu_halted), .npu_busy(npu_busy), .npu_done(npu_done),
        .total_cycles(total_cycles),
        .cpu_r0(cpu_r0), .cpu_r1(cpu_r1), .cpu_r2(cpu_r2),
        .npu_argmax_class(npu_argmax_class), .npu_argmax_val(npu_argmax_val)
    );

    integer r, c, k, ref_cls;
    reg signed [31:0] acc, ref_max;

    initial begin
        // 1. Load compiled firmware directly into CPU Instruction ROM!
        $readmemh("firmware.hex", dut.imem);

        // 2. Load On-Chip SRAM with a fresh neural test batch (different weights -> different winning class!)
        for (r = 0; r < 16; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                dut.sram_A[r][k] = ((r * 7 + k * 3 + 2) % 15) - 7;

        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                dut.sram_W[k][c] = ((k * 13 + c * 5 + 1) % 17) - 8;

        // Compute ground-truth Argmax for row 0
        ref_max = -32'sd2147483647;
        ref_cls = 0;
        for (c = 0; c < 16; c = c + 1) begin
            acc = 32'sd0;
            for (k = 0; k < 64; k = k + 1)
                acc = acc + dut.sram_A[0][k] * dut.sram_W[k][c];
            if (acc < 0) acc = 32'sd0;
            if (acc > ref_max) begin
                ref_max = acc;
                ref_cls = c;
            end
        end

        // 3. Boot SoC from firmware.hex!
        rst = 1; #6; rst = 0;
        wait (cpu_halted == 1'b1);
        #5;

        $display("=== BOOT DU SoC VERILOG DEPUIS firmware.hex (COMPILÉ PAR soc_compiler.py) ===\n");
        $display("  Firmware chargé  : ai_firmware.asm -> firmware.hex");
        $display("  Classe gagnante  : Classe #%0d (attendu #%0d) [%s]",
                 cpu_r0, ref_cls, (cpu_r0 == ref_cls) ? "OK" : "ERR");
        $display("  Score gagnant    : %0d (attendu %0d) [%s]",
                 $signed(cpu_r1), ref_max, ($signed(cpu_r1) == ref_max) ? "OK" : "ERR");
        $display("  Boucles CPU //   : %0d itérations pendant le calcul NPU", cpu_r2);
        $display("  Temps total      : %0d cycles (%0d ns @ 350 MHz)", total_cycles, (total_cycles * 1000) / 350);
        $display("\n=== VERDICT BOOT FIRMWARE -> SoC : %s ===",
                 (cpu_r0 == ref_cls && $signed(cpu_r1) == ref_max) ? "PASS (100% EXACT)" : "FAIL");
        $finish;
    end
endmodule

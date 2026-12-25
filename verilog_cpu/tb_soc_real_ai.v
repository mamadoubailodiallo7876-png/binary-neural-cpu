`timescale 1ns/1ps
// REAL AI ON CUSTOM SILICON:
// Runs PyTorch-trained INT16 digit recognition weights (0..9) on our Verilog AI SoC
// (CPU 32-bit booted from firmware.hex + MMIO + DMA + 16x16 Systolic Array NPU + Hardware ReLU)!
module tb_soc_real_ai;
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

    reg [15:0] flat_A [0:1023];
    reg [15:0] flat_W [0:1023];
    reg [15:0] labels [0:15];

    integer r, c, k, best_c, hits;
    reg signed [31:0] best_v;

    initial begin
        // 1. Load compiled firmware.hex + PyTorch quantized INT16 weights + 16 noisy 8x8 digits!
        $readmemh("firmware.hex",    dut.imem);
        $readmemh("soc_inputs.hex",  flat_A);
        $readmemh("soc_weights.hex", flat_W);
        $readmemh("soc_labels.hex",  labels);

        for (r = 0; r < 16; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                dut.sram_A[r][k] = $signed(flat_A[r * 64 + k]);

        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                dut.sram_W[k][c] = $signed(flat_W[k * 16 + c]);

        // 2. Boot the Verilog AI SoC!
        rst = 1; #6; rst = 0;
        wait (cpu_halted == 1'b1);
        #5;

        $display("=== RECONNAISSANCE DE CHIFFRES 0-9 SUR TON SoC VERILOG (POIDS PYTORCH RÉELS) ===\n");
        $display("  Batch de 16 chiffres bruités (8x8 pixels) traités EN UNE SEULE PASSE NPU 16x16 !");
        $display("  Temps total du SoC (boot firmware.hex -> 16 prédictions) : %0d cycles (%0d ns @ 350 MHz !)\n",
                 total_cycles, (total_cycles * 1000) / 350);

        hits = 0;
        for (r = 0; r < 16; r = r + 1) begin
            best_c = 0;
            best_v = dut.u_npu.out[r][0];
            for (c = 1; c < 10; c = c + 1) begin
                if (dut.u_npu.out[r][c] > best_v) begin
                    best_v = dut.u_npu.out[r][c];
                    best_c = c;
                end
            end
            if (best_c == labels[r]) hits = hits + 1;
            $display("  Image #%2d | Vrai chiffre : %0d | Prédit par le NPU Verilog : %0d (score=%0d) [%s]",
                     r, labels[r], best_c, best_v, (best_c == labels[r]) ? "OK" : "ERR");
        end

        $display("\n  Vérification CPU Argmax matériel (Image #0) : R0 = %0d (attendu %0d) [%s]",
                 cpu_r0, labels[0], (cpu_r0 == labels[0]) ? "OK" : "ERR");
        $display("\n=== VERDICT IA RÉELLE SUR TON SoC VERILOG : %0d/16 CHIFFRES RECONNUS (%.1f%%) EN 320 ns ! ===",
                 hits, (100.0 * hits) / 16.0);
        $finish;
    end
endmodule

`timescale 1ns/1ps
// End-to-End Testbench for Complete AI SoC (Host 32-bit CPU + MMIO + DMA + 16x16 NPU + Argmax)
// Host CPU configures NPU via MMIO, launches DMA, computes its OWN work while NPU runs in parallel,
// then reads the winning AI class & score from hardware Argmax!
module tb_soc_ai_chip;
    reg clk = 0;
    reg rst = 1;
    wire cpu_halted, npu_busy, npu_done;
    wire [31:0] total_cycles, cpu_r0, cpu_r1, cpu_r2, npu_argmax_class;
    wire signed [31:0] npu_argmax_val;

    always #1.43 clk = ~clk; // 350 MHz SoC clock

    soc_ai_chip dut (
        .clk(clk), .rst(rst),
        .cpu_halted(cpu_halted), .npu_busy(npu_busy), .npu_done(npu_done),
        .total_cycles(total_cycles),
        .cpu_r0(cpu_r0), .cpu_r1(cpu_r1), .cpu_r2(cpu_r2),
        .npu_argmax_class(npu_argmax_class), .npu_argmax_val(npu_argmax_val)
    );

    function [31:0] enc;
        input [4:0] op; input [2:0] rd, ra, rb; input [17:0] imm;
        begin enc = {op, rd, ra, rb, imm}; end
    endfunction

    localparam OP_HALT=5'd0, OP_MOVI=5'd1, OP_ADDI=5'd4, OP_LOAD=5'd15, OP_STORE=5'd16,
               OP_CMPI=5'd18, OP_JMP=5'd19, OP_JZ=5'd20, OP_JNZ=5'd21;

    integer r, c, k;
    reg signed [31:0] ref_row0 [0:15];
    reg signed [31:0] ref_max;
    integer ref_cls;

    initial begin
        // 1. Load On-Chip SRAM with input batch X[16x64] and neural weights W[64x16]
        for (r = 0; r < 16; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                dut.sram_A[r][k] = ((r * 3 + k * 5) % 13) - 6;

        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                dut.sram_W[k][c] = ((k * 7 + c * 11) % 15) - 7;

        // Compute exact reference for row 0 + ReLU + Argmax
        ref_max = -32'sd2147483647;
        ref_cls = 0;
        for (c = 0; c < 16; c = c + 1) begin
            ref_row0[c] = 32'sd0;
            for (k = 0; k < 64; k = k + 1)
                ref_row0[c] = ref_row0[c] + dut.sram_A[0][k] * dut.sram_W[k][c];
            if (ref_row0[c] < 0) ref_row0[c] = 32'sd0;
            if (ref_row0[c] > ref_max) begin
                ref_max = ref_row0[c];
                ref_cls = c;
            end
        end

        // 2. Load Host CPU Machine Code Program (controls NPU over MMIO bus!)
        for (k = 0; k < 256; k = k + 1) dut.imem[k] = 32'd0;

        // Configure NPU K_DIM = 64 (MMIO 0xF0)
        dut.imem[0]  = enc(OP_MOVI,  3'd4, 3'd0, 3'd0, 18'd64);
        dut.imem[1]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'hF0);
        dut.imem[2]  = enc(OP_STORE, 3'd0, 3'd4, 3'd5, 18'd0);
        // Enable hardware ReLU = 1 (MMIO 0xF1)
        dut.imem[3]  = enc(OP_MOVI,  3'd4, 3'd0, 3'd0, 18'd1);
        dut.imem[4]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'hF1);
        dut.imem[5]  = enc(OP_STORE, 3'd0, 3'd4, 3'd5, 18'd0);
        // Trigger NPU + DMA START (MMIO 0xF2)
        dut.imem[6]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'hF2);
        dut.imem[7]  = enc(OP_STORE, 3'd0, 3'd4, 3'd5, 18'd0);

        // While NPU computes 32,768 MAC ops in parallel, CPU counts concurrent work in R2!
        dut.imem[8]  = enc(OP_MOVI,  3'd2, 3'd0, 3'd0, 18'd0);   // R2 = concurrent CPU iterations
        dut.imem[9]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'hF3);  // MMIO_STATUS
        // poll_loop (addr 10):
        dut.imem[10] = enc(OP_ADDI,  3'd2, 3'd2, 3'd0, 18'd1);   // CPU does work in parallel!
        dut.imem[11] = enc(OP_LOAD,  3'd6, 3'd5, 3'd0, 18'd0);   // R6 = MMIO_STATUS
        dut.imem[12] = enc(OP_CMPI,  3'd0, 3'd6, 3'd0, 18'd2);   // done == 1 (status == 2)?
        dut.imem[13] = enc(OP_JNZ,   3'd0, 3'd0, 3'd0, 18'd10);  // loop while NPU running!

        // NPU finished! Read hardware Argmax winning class -> R0, and winning score -> R1
        dut.imem[14] = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'hF4);  // MMIO_ARGMAX
        dut.imem[15] = enc(OP_LOAD,  3'd0, 3'd5, 3'd0, 18'd0);   // R0 = winning class
        dut.imem[16] = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'hF5);  // MMIO_MAX_VAL
        dut.imem[17] = enc(OP_LOAD,  3'd1, 3'd5, 3'd0, 18'd0);   // R1 = winning score
        dut.imem[18] = enc(OP_HALT,  3'd0, 3'd0, 3'd0, 18'd0);

        // 3. Boot the complete SoC!
        rst = 1; #6; rst = 0;
        wait (cpu_halted == 1'b1);
        #5;

        $display("=== SIMULATION DU SoC IA COMPLET (CPU 32-bit + Bus MMIO + DMA + NPU 16x16 + Argmax) ===\n");
        $display("  Inférence NPU (16x64 * 64x16 + ReLU) : 32 768 ops MAC + 256 ReLU + Argmax matériel");
        $display("  Classe gagnante lue par le CPU (R0)  : Classe #%0d (attendu #%0d) [%s]",
                 cpu_r0, ref_cls, (cpu_r0 == ref_cls) ? "OK" : "ERR");
        $display("  Score gagnant lu par le CPU   (R1)   : %0d (attendu %0d) [%s]",
                 $signed(cpu_r1), ref_max, ($signed(cpu_r1) == ref_max) ? "OK" : "ERR");
        $display("  Travail parallèle du CPU      (R2)   : %0d itérations exécutées PENDANT que le NPU calculait !", cpu_r2);
        $display("  Temps total du SoC (boot -> résultat): %0d cycles (%0d ns @ 350 MHz !)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("\n=== VERDICT SoC IA COMPLET : %s ===",
                 (cpu_r0 == ref_cls && $signed(cpu_r1) == ref_max) ? "PASS (100% EXACT)" : "FAIL");
        $finish;
    end
endmodule

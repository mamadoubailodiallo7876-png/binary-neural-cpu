`timescale 1ns/1ps
// Testbench for 4-Core 128-bit SIMD Vector Processor (16 parallel 32-bit lanes @ 350 MHz)
module tb_simd_multicore;
    reg clk = 0;
    reg rst = 1;
    wire [3:0]  core_halted;
    wire        all_halted;
    wire [31:0] wall_cycles, total_ops;
    wire [31:0] c0_r0, c1_r0, c2_r0, c3_r0, reduced_sum_r0;

    always #1.43 clk = ~clk; // 350 MHz

    multicore_simd_cpu32 dut (
        .clk(clk), .rst(rst),
        .core_halted(core_halted), .all_halted(all_halted),
        .wall_cycles(wall_cycles), .total_ops(total_ops),
        .c0_r0(c0_r0), .c1_r0(c1_r0), .c2_r0(c2_r0), .c3_r0(c3_r0),
        .reduced_sum_r0(reduced_sum_r0)
    );

    function [31:0] enc;
        input [4:0] op; input [2:0] rd, ra, rb; input [17:0] imm;
        begin enc = {op, rd, ra, rb, imm}; end
    endfunction

    localparam OP_HALT=5'd0, OP_MOVI=5'd1, OP_ADDI=5'd4, OP_CMPI=5'd18, OP_JMP=5'd19, OP_JGT=5'd22,
               OP_VLOAD=5'd24, OP_VSTORE=5'd25, OP_VADD=5'd26, OP_VMUL=5'd27,
               OP_VMAC=5'd28, OP_VDOT=5'd29, OP_VZERO=5'd30, OP_VSUM=5'd31;

    function [127:0] pack4;
        input [31:0] x3, x2, x1, x0;
        begin pack4 = {x3, x2, x1, x0}; end
    endfunction

    integer k, lane;
    reg [31:0] expected_dot;
    real opc, gops;
    integer pass_count = 0;

    initial begin
        $display("=== PROCESSEUR 4 CŒURS SIMD 128 BITS (16 VOIES 32-BIT PARALLÈLES @ 350 MHz) ===\n");

        // =================================================================
        // BENCHMARK 1: 256-Element AI Dot Product (Sum_{i=0..255} A[i] * B[i])
        // Split across 4 cores (64 elements = 16x 128-bit vectors per core)
        // Uses VLOAD + VMAC (8 ops/core/cycle = 32 ops/cycle across 4 cores!) + VSUM
        // =================================================================
        expected_dot = 32'd0;
        for (k = 0; k < 16; k = k + 1) begin
            // Core 0: elements 0..63  (vmem[0..15] = A, vmem[16..31] = B)
            dut.core0.vmem[k]    = pack4(4*k+4, 4*k+3, 4*k+2, 4*k+1);
            dut.core0.vmem[16+k] = pack4(2, 3, 4, 5);
            // Core 1: elements 64..127
            dut.core1.vmem[k]    = pack4(64+4*k+4, 64+4*k+3, 64+4*k+2, 64+4*k+1);
            dut.core1.vmem[16+k] = pack4(2, 3, 4, 5);
            // Core 2: elements 128..191
            dut.core2.vmem[k]    = pack4(128+4*k+4, 128+4*k+3, 128+4*k+2, 128+4*k+1);
            dut.core2.vmem[16+k] = pack4(2, 3, 4, 5);
            // Core 3: elements 192..255
            dut.core3.vmem[k]    = pack4(192+4*k+4, 192+4*k+3, 192+4*k+2, 192+4*k+1);
            dut.core3.vmem[16+k] = pack4(2, 3, 4, 5);
        end

        // Reference dot product
        for (k = 0; k < 64; k = k + 1) begin
            expected_dot = expected_dot
                + (4*k + 1) * 5 + (4*k + 2) * 4 + (4*k + 3) * 3 + (4*k + 4) * 2;
        end

        // Identical unrolled-style SIMD loop on all 4 cores:
        // V0 = accumulator (0), R1 = idx (0..15)
        // loop: VLOAD V1, [R1+0]; VLOAD V2, [R1+16]; VMAC V0, V1, V2; R1++; CMP R1, 15; JGT done; JMP loop
        // done: VSUM R0, V0; HALT
        for (k = 0; k < 256; k = k + 1) begin
            dut.core0.imem[k] = 0; dut.core1.imem[k] = 0;
            dut.core2.imem[k] = 0; dut.core3.imem[k] = 0;
        end

        // Load program to all 4 cores
        dut.core0.imem[0]=enc(OP_VZERO,3'd0,3'd0,3'd0,18'd0);  dut.core1.imem[0]=dut.core0.imem[0]; dut.core2.imem[0]=dut.core0.imem[0]; dut.core3.imem[0]=dut.core0.imem[0];
        dut.core0.imem[1]=enc(OP_MOVI, 3'd1,3'd0,3'd0,18'd0);  dut.core1.imem[1]=dut.core0.imem[1]; dut.core2.imem[1]=dut.core0.imem[1]; dut.core3.imem[1]=dut.core0.imem[1];
        dut.core0.imem[2]=enc(OP_CMPI, 3'd0,3'd1,3'd0,18'd15); dut.core1.imem[2]=dut.core0.imem[2]; dut.core2.imem[2]=dut.core0.imem[2]; dut.core3.imem[2]=dut.core0.imem[2];
        dut.core0.imem[3]=enc(OP_JGT,  3'd0,3'd0,3'd0,18'd9);  dut.core1.imem[3]=dut.core0.imem[3]; dut.core2.imem[3]=dut.core0.imem[3]; dut.core3.imem[3]=dut.core0.imem[3];
        dut.core0.imem[4]=enc(OP_VLOAD,3'd1,3'd1,3'd0,18'd0);  dut.core1.imem[4]=dut.core0.imem[4]; dut.core2.imem[4]=dut.core0.imem[4]; dut.core3.imem[4]=dut.core0.imem[4];
        dut.core0.imem[5]=enc(OP_VLOAD,3'd2,3'd1,3'd0,18'd16); dut.core1.imem[5]=dut.core0.imem[5]; dut.core2.imem[5]=dut.core0.imem[5]; dut.core3.imem[5]=dut.core0.imem[5];
        dut.core0.imem[6]=enc(OP_VMAC, 3'd0,3'd1,3'd2,18'd0);  dut.core1.imem[6]=dut.core0.imem[6]; dut.core2.imem[6]=dut.core0.imem[6]; dut.core3.imem[6]=dut.core0.imem[6];
        dut.core0.imem[7]=enc(OP_ADDI, 3'd1,3'd1,3'd0,18'd1);  dut.core1.imem[7]=dut.core0.imem[7]; dut.core2.imem[7]=dut.core0.imem[7]; dut.core3.imem[7]=dut.core0.imem[7];
        dut.core0.imem[8]=enc(OP_JMP,  3'd0,3'd0,3'd0,18'd2);  dut.core1.imem[8]=dut.core0.imem[8]; dut.core2.imem[8]=dut.core0.imem[8]; dut.core3.imem[8]=dut.core0.imem[8];
        dut.core0.imem[9]=enc(OP_VSUM, 3'd0,3'd0,3'd0,18'd0);  dut.core1.imem[9]=dut.core0.imem[9]; dut.core2.imem[9]=dut.core0.imem[9]; dut.core3.imem[9]=dut.core0.imem[9];
        dut.core0.imem[10]=enc(OP_HALT,3'd0,3'd0,3'd0,18'd0);  dut.core1.imem[10]=dut.core0.imem[10]; dut.core2.imem[10]=dut.core0.imem[10]; dut.core3.imem[10]=dut.core0.imem[10];

        rst = 1; #6; rst = 0;
        wait (all_halted == 1'b1);
        #5;

        opc  = (1.0 * total_ops) / wall_cycles;
        gops = (opc * 350.0) / 1000.0;
        $display("[BENCHMARK 1] PRODUIT SCALAIRE IA 256 ÉLÉMENTS (VMAC 128-bit sur 4 cœurs) :");
        $display("  Résultat matériel = %0d (attendu %0d) [%s]", reduced_sum_r0, expected_dot, (reduced_sum_r0 == expected_dot) ? "OK" : "ERR");
        $display("  Temps réel        = %0d cycles (%0d ns @ 350 MHz) | %0d ops totales", wall_cycles, (wall_cycles * 1000) / 350, total_ops);
        $display("  Débit vectoriel   = %.2f ops/cycle -> %.2f milliards d'ops/sec (%.2f GOPS) !\n", opc, gops, gops);
        if (reduced_sum_r0 == expected_dot) pass_count = pass_count + 1;

        // =================================================================
        // BENCHMARK 2: PEAK VMAC BURST (16 back-to-back VMACs = 512 arithmetic ops across 4 cores!)
        // Demonstrates peak 32 ops/cycle = 11.2 GOPS @ 350 MHz!
        // =================================================================
        for (k = 0; k < 256; k = k + 1) begin
            dut.core0.imem[k] = 0; dut.core1.imem[k] = 0;
            dut.core2.imem[k] = 0; dut.core3.imem[k] = 0;
        end
        dut.core0.vmem[0] = {32'd10, 32'd20, 32'd30, 32'd40}; dut.core0.vmem[1] = {32'd2, 32'd2, 32'd2, 32'd2};
        dut.core1.vmem[0] = {32'd10, 32'd20, 32'd30, 32'd40}; dut.core1.vmem[1] = {32'd2, 32'd2, 32'd2, 32'd2};
        dut.core2.vmem[0] = {32'd10, 32'd20, 32'd30, 32'd40}; dut.core2.vmem[1] = {32'd2, 32'd2, 32'd2, 32'd2};
        dut.core3.vmem[0] = {32'd10, 32'd20, 32'd30, 32'd40}; dut.core3.vmem[1] = {32'd2, 32'd2, 32'd2, 32'd2};

        dut.core0.imem[0]=enc(OP_VZERO,3'd0,3'd0,3'd0,18'd0);
        dut.core0.imem[1]=enc(OP_VLOAD,3'd1,3'd0,3'd0,18'd0);
        dut.core0.imem[2]=enc(OP_VLOAD,3'd2,3'd0,3'd0,18'd1);
        for (k = 3; k < 19; k = k + 1) dut.core0.imem[k] = enc(OP_VMAC, 3'd0, 3'd1, 3'd2, 18'd0); // 16x VMAC!
        dut.core0.imem[19]=enc(OP_VSUM, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core0.imem[20]=enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        for (k = 0; k <= 20; k = k + 1) begin
            dut.core1.imem[k] = dut.core0.imem[k];
            dut.core2.imem[k] = dut.core0.imem[k];
            dut.core3.imem[k] = dut.core0.imem[k];
        end

        rst = 1; #6; rst = 0;
        wait (all_halted == 1'b1);
        #5;

        // Per core: 16 * (10+20+30+40)*2 = 16 * 200 = 3200 -> 4 cores = 12800
        opc  = (1.0 * total_ops) / wall_cycles;
        gops = (opc * 350.0) / 1000.0;
        $display("[BENCHMARK 2] RAFALE IA VMAC (16 VMAC/cœur = 512 ops arithmétiques en rafale) :");
        $display("  Somme 4 cœurs     = %0d (attendu 12800) [%s]", reduced_sum_r0, (reduced_sum_r0 == 12800) ? "OK" : "ERR");
        $display("  Temps réel        = %0d cycles (%0d ns @ 350 MHz) | %0d ops totales", wall_cycles, (wall_cycles * 1000) / 350, total_ops);
        $display("  Débit mesuré      = %.2f ops/cycle -> %.2f milliards d'ops/sec (%.2f GOPS) !", opc, gops, gops);
        if (reduced_sum_r0 == 12800) pass_count = pass_count + 1;

        $display("\n=== VERDICT 4-CŒURS SIMD 128 BITS : %0d/2 PASS ===", pass_count);
        $finish;
    end
endmodule

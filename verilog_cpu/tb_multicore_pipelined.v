`timescale 1ns/1ps
// Testbench for 4-Core 5-Stage Pipelined Processor with 2-Bit Branch Predictors @ 350 MHz
module tb_multicore_pipelined;
    reg clk = 0;
    reg rst = 1;
    wire [3:0]  core_halted;
    wire        all_halted;
    wire [31:0] wall_cycles, total_retired, total_flushes, total_bp_hits, total_bp_misses;
    wire [31:0] c0_r0, c0_r1, c1_r0, c1_r1, c2_r0, c2_r1, c3_r0, c3_r1, reduced_sum_r0;

    always #1.43 clk = ~clk; // 350 MHz clock

    multicore_pipelined_cpu32 dut (
        .clk(clk), .rst(rst),
        .core_halted(core_halted), .all_halted(all_halted),
        .wall_cycles(wall_cycles), .total_retired(total_retired),
        .total_flushes(total_flushes), .total_bp_hits(total_bp_hits), .total_bp_misses(total_bp_misses),
        .c0_r0(c0_r0), .c0_r1(c0_r1), .c1_r0(c1_r0), .c1_r1(c1_r1),
        .c2_r0(c2_r0), .c2_r1(c2_r1), .c3_r0(c3_r0), .c3_r1(c3_r1),
        .reduced_sum_r0(reduced_sum_r0)
    );

    function [31:0] enc;
        input [4:0] op; input [2:0] rd, ra, rb; input [17:0] imm;
        begin enc = {op, rd, ra, rb, imm}; end
    endfunction

    localparam OP_HALT=5'd0, OP_MOVI=5'd1, OP_MOV=5'd2, OP_ADD=5'd3, OP_ADDI=5'd4,
               OP_SUBI=5'd6, OP_MUL=5'd7, OP_MOD=5'd9,
               OP_CMPI=5'd18, OP_JMP=5'd19, OP_JZ=5'd20, OP_JGT=5'd22,
               OP_PUSH=5'd24, OP_POP=5'd25, OP_CALL=5'd26, OP_RET=5'd27;

    integer k;
    task clear_all_cores;
        begin
            for (k = 0; k < 256; k = k + 1) begin
                dut.core0.imem[k] = 32'd0; dut.core0.dmem[k] = 32'd0;
                dut.core1.imem[k] = 32'd0; dut.core1.dmem[k] = 32'd0;
                dut.core2.imem[k] = 32'd0; dut.core2.dmem[k] = 32'd0;
                dut.core3.imem[k] = 32'd0; dut.core3.dmem[k] = 32'd0;
            end
        end
    endtask

    task run_all;
        begin
            rst = 1; #6; rst = 0;
            wait (all_halted == 1'b1);
            #5;
        end
    endtask

    integer pass_count = 0;
    real bp_acc, ipc, mips;

    initial begin
        $display("=== 4 CŒURS PIPELINÉS 5 ÉTAGES + PRÉDICTEUR DE BRANCHEMENT 2 BITS (@ 350 MHz) ===\n");

        // BENCHMARK 1: 4 different programs simultaneously
        clear_all_cores();
        // Core 0: Fibonacci F(20) = 6765
        dut.core0.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core0.imem[1]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);
        dut.core0.imem[2]  = enc(OP_MOVI, 3'd2, 3'd0, 3'd0, 18'd20);
        dut.core0.imem[3]  = enc(OP_CMPI, 3'd0, 3'd2, 3'd0, 18'd0);
        dut.core0.imem[4]  = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd10);
        dut.core0.imem[5]  = enc(OP_ADD,  3'd3, 3'd0, 3'd1, 18'd0);
        dut.core0.imem[6]  = enc(OP_MOV,  3'd0, 3'd1, 3'd0, 18'd0);
        dut.core0.imem[7]  = enc(OP_MOV,  3'd1, 3'd3, 3'd0, 18'd0);
        dut.core0.imem[8]  = enc(OP_SUBI, 3'd2, 3'd2, 3'd0, 18'd1);
        dut.core0.imem[9]  = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd3);
        dut.core0.imem[10] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 1: Recursive Factorial 10! = 3628800
        dut.core1.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd10);
        dut.core1.imem[1]  = enc(OP_CALL, 3'd0, 3'd0, 3'd0, 18'd3);
        dut.core1.imem[2]  = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core1.imem[3]  = enc(OP_CMPI, 3'd0, 3'd0, 3'd0, 18'd1);
        dut.core1.imem[4]  = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd7);
        dut.core1.imem[5]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);
        dut.core1.imem[6]  = enc(OP_RET,  3'd0, 3'd0, 3'd0, 18'd0);
        dut.core1.imem[7]  = enc(OP_PUSH, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core1.imem[8]  = enc(OP_SUBI, 3'd0, 3'd0, 3'd0, 18'd1);
        dut.core1.imem[9]  = enc(OP_CALL, 3'd0, 3'd0, 3'd0, 18'd3);
        dut.core1.imem[10] = enc(OP_POP,  3'd0, 3'd0, 3'd0, 18'd0);
        dut.core1.imem[11] = enc(OP_MUL,  3'd1, 3'd1, 3'd0, 18'd0);
        dut.core1.imem[12] = enc(OP_RET,  3'd0, 3'd0, 3'd0, 18'd0);

        // Core 2: Euclid GCD(1071, 462) = 21
        dut.core2.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd1071);
        dut.core2.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd462);
        dut.core2.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd0);
        dut.core2.imem[3] = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd8);
        dut.core2.imem[4] = enc(OP_MOD,  3'd2, 3'd0, 3'd1, 18'd0);
        dut.core2.imem[5] = enc(OP_MOV,  3'd0, 3'd1, 3'd0, 18'd0);
        dut.core2.imem[6] = enc(OP_MOV,  3'd1, 3'd2, 3'd0, 18'd0);
        dut.core2.imem[7] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.core2.imem[8] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 3: Sum of squares 1..15 = 1240
        dut.core3.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core3.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);
        dut.core3.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd15);
        dut.core3.imem[3] = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd8);
        dut.core3.imem[4] = enc(OP_MUL,  3'd2, 3'd1, 3'd1, 18'd0);
        dut.core3.imem[5] = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0);
        dut.core3.imem[6] = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);
        dut.core3.imem[7] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.core3.imem[8] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        run_all();
        bp_acc = (100.0 * total_bp_hits) / (total_bp_hits + total_bp_misses);
        $display("[BENCHMARK 1] 4 programmes simultanés :");
        $display("  Core 0 F(20)=%0d | Core 1 10!=%0d | Core 2 GCD=%0d | Core 3 SumSq=%0d", c0_r0, c1_r1, c2_r0, c3_r0);
        $display("  Temps réel : %0d cycles (%0d ns @ 350 MHz) | Prédicteur 2-bit : %0d hits / %0d misses (%.1f%% précision !)\n",
                 wall_cycles, (wall_cycles * 1000) / 350, total_bp_hits, total_bp_misses, bp_acc);
        if (c0_r0 == 6765 && c1_r1 == 3628800 && c2_r0 == 21 && c3_r0 == 1240) pass_count = pass_count + 1;

        // BENCHMARK 2: 4-Core Parallel Map-Reduce (Sum 1..400 = 80,200)
        clear_all_cores();
        // Core 0: 1..100
        dut.core0.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core0.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);
        dut.core0.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd100);
        dut.core0.imem[3] = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd7);
        dut.core0.imem[4] = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0);
        dut.core0.imem[5] = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);
        dut.core0.imem[6] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.core0.imem[7] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 1: 101..200
        dut.core1.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core1.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd101);
        dut.core1.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd200);
        dut.core1.imem[3] = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd7);
        dut.core1.imem[4] = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0);
        dut.core1.imem[5] = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);
        dut.core1.imem[6] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.core1.imem[7] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 2: 201..300
        dut.core2.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core2.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd201);
        dut.core2.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd300);
        dut.core2.imem[3] = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd7);
        dut.core2.imem[4] = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0);
        dut.core2.imem[5] = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);
        dut.core2.imem[6] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.core2.imem[7] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 3: 301..400
        dut.core3.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core3.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd301);
        dut.core3.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd400);
        dut.core3.imem[3] = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd7);
        dut.core3.imem[4] = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0);
        dut.core3.imem[5] = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);
        dut.core3.imem[6] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.core3.imem[7] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        run_all();
        bp_acc = (100.0 * total_bp_hits) / (total_bp_hits + total_bp_misses);
        ipc    = (1.0 * total_retired) / wall_cycles;
        mips   = ipc * 350.0;
        $display("[BENCHMARK 2] MAP-REDUCE 4 CŒURS PIPELINÉS + PRÉDICTEUR (Somme 1..400) :");
        $display("  Somme matérielle = %0d (attendu 80200) [%s]", reduced_sum_r0, (reduced_sum_r0 == 80200) ? "OK" : "ERR");
        $display("  Prédicteur 2-bit : %0d hits / %0d misses (%.2f%% précision !)", total_bp_hits, total_bp_misses, bp_acc);
        $display("  Temps réel       : %0d cycles (%0d ns @ 350 MHz) | %.2f IPC | %.0f MIPS (%.2f milliard instr/s !)",
                 wall_cycles, (wall_cycles * 1000) / 350, ipc, mips, mips / 1000.0);
        if (reduced_sum_r0 == 80200) pass_count = pass_count + 1;

        $display("\n=== VERDICT BOSS FINAL 4-CŒURS PIPELINÉS + BP : %0d/2 PASS ===", pass_count);
        $finish;
    end
endmodule

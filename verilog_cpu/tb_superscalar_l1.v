`timescale 1ns/1ps
// Testbench for 4-Core 2-Way Superscalar (8 parallel ALUs) + L1 Data Cache Processor @ 350 MHz
module tb_superscalar_l1;
    reg clk = 0;
    reg rst = 1;
    wire [3:0]  core_halted;
    wire        all_halted;
    wire [31:0] wall_cycles, total_retired, total_dual_issues, total_l1_hits, total_l1_misses;
    wire [31:0] c0_r0, c1_r0, c2_r0, c3_r0, reduced_sum_r0;

    always #1.43 clk = ~clk; // 350 MHz clock

    multicore_superscalar_l1 dut (
        .clk(clk), .rst(rst),
        .core_halted(core_halted), .all_halted(all_halted),
        .wall_cycles(wall_cycles), .total_retired(total_retired),
        .total_dual_issues(total_dual_issues),
        .total_l1_hits(total_l1_hits), .total_l1_misses(total_l1_misses),
        .c0_r0(c0_r0), .c1_r0(c1_r0), .c2_r0(c2_r0), .c3_r0(c3_r0),
        .reduced_sum_r0(reduced_sum_r0)
    );

    function [31:0] enc;
        input [4:0] op; input [2:0] rd, ra, rb; input [17:0] imm;
        begin enc = {op, rd, ra, rb, imm}; end
    endfunction

    localparam OP_HALT=5'd0, OP_MOVI=5'd1, OP_ADD=5'd3, OP_ADDI=5'd4,
               OP_LOAD=5'd15, OP_CMPI=5'd18, OP_JMP=5'd19, OP_JZ=5'd20, OP_JGT=5'd22;

    integer k;
    task clear_all;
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
    real ipc, mips, l1_rate;

    initial begin
        $display("=== 4 CŒURS SUPERSCALAIRES DUAL-ISSUE (8 ALU EN PARALLÈLE) + CACHE L1 (@ 350 MHz) ===\n");

        // =================================================================
        // BENCHMARK 1: Superscalar Dual-Issue Map-Reduce (Sum 1..400 = 80,200)
        // Each core runs 2 independent accumulators (odd + even) so Pipe0 & Pipe1 execute in parallel!
        // =================================================================
        clear_all();

        // Helper pattern per core:
        // R0 = sum_odd, R2 = sum_even, R1 = i_odd (start), R3 = i_even (start+1), limit = end
        // Loop pairs independent instructions so hardware Dual-Issue fires EVERY cycle:
        //   ADD R0, R0, R1  || ADD R2, R2, R3    (1 cycle for 2 ADDs!)
        //   ADDI R1, R1, 2  || ADDI R3, R3, 2    (1 cycle for 2 ADDIs!)
        //   CMPI R1, limit  -> JGT done -> JMP loop

        // Core 0: 1..100
        dut.core0.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core0.imem[1]  = enc(OP_MOVI, 3'd2, 3'd0, 3'd0, 18'd0);
        dut.core0.imem[2]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);
        dut.core0.imem[3]  = enc(OP_MOVI, 3'd3, 3'd0, 3'd0, 18'd2);
        dut.core0.imem[4]  = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd100);
        dut.core0.imem[5]  = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd11);
        dut.core0.imem[6]  = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0); // Dual-issue pair 1
        dut.core0.imem[7]  = enc(OP_ADD,  3'd2, 3'd2, 3'd3, 18'd0);
        dut.core0.imem[8]  = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd2); // Dual-issue pair 2
        dut.core0.imem[9]  = enc(OP_ADDI, 3'd3, 3'd3, 3'd0, 18'd2);
        dut.core0.imem[10] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd4);
        dut.core0.imem[11] = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0);
        dut.core0.imem[12] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 1: 101..200
        dut.core1.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core1.imem[1]  = enc(OP_MOVI, 3'd2, 3'd0, 3'd0, 18'd0);
        dut.core1.imem[2]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd101);
        dut.core1.imem[3]  = enc(OP_MOVI, 3'd3, 3'd0, 3'd0, 18'd102);
        dut.core1.imem[4]  = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd200);
        dut.core1.imem[5]  = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd11);
        dut.core1.imem[6]  = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0);
        dut.core1.imem[7]  = enc(OP_ADD,  3'd2, 3'd2, 3'd3, 18'd0);
        dut.core1.imem[8]  = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd2);
        dut.core1.imem[9]  = enc(OP_ADDI, 3'd3, 3'd3, 3'd0, 18'd2);
        dut.core1.imem[10] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd4);
        dut.core1.imem[11] = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0);
        dut.core1.imem[12] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 2: 201..300
        dut.core2.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core2.imem[1]  = enc(OP_MOVI, 3'd2, 3'd0, 3'd0, 18'd0);
        dut.core2.imem[2]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd201);
        dut.core2.imem[3]  = enc(OP_MOVI, 3'd3, 3'd0, 3'd0, 18'd202);
        dut.core2.imem[4]  = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd300);
        dut.core2.imem[5]  = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd11);
        dut.core2.imem[6]  = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0);
        dut.core2.imem[7]  = enc(OP_ADD,  3'd2, 3'd2, 3'd3, 18'd0);
        dut.core2.imem[8]  = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd2);
        dut.core2.imem[9]  = enc(OP_ADDI, 3'd3, 3'd3, 3'd0, 18'd2);
        dut.core2.imem[10] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd4);
        dut.core2.imem[11] = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0);
        dut.core2.imem[12] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Core 3: 301..400
        dut.core3.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core3.imem[1]  = enc(OP_MOVI, 3'd2, 3'd0, 3'd0, 18'd0);
        dut.core3.imem[2]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd301);
        dut.core3.imem[3]  = enc(OP_MOVI, 3'd3, 3'd0, 3'd0, 18'd302);
        dut.core3.imem[4]  = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd400);
        dut.core3.imem[5]  = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd11);
        dut.core3.imem[6]  = enc(OP_ADD,  3'd0, 3'd0, 3'd1, 18'd0);
        dut.core3.imem[7]  = enc(OP_ADD,  3'd2, 3'd2, 3'd3, 18'd0);
        dut.core3.imem[8]  = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd2);
        dut.core3.imem[9]  = enc(OP_ADDI, 3'd3, 3'd3, 3'd0, 18'd2);
        dut.core3.imem[10] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd4);
        dut.core3.imem[11] = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0);
        dut.core3.imem[12] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        run_all();
        ipc  = (1.0 * total_retired) / wall_cycles;
        mips = ipc * 350.0;
        $display("[BENCHMARK 1] SUPERSCALAIRE 4 CŒURS (Somme 1..400, 8 ALU en parallèle) :");
        $display("  Somme matérielle = %0d (attendu 80200) [%s]", reduced_sum_r0, (reduced_sum_r0 == 80200) ? "OK" : "ERR");
        $display("  Dual-Issues      = %0d paires exécutées en 1 cycle | %0d instructions en %0d cycles !",
                 total_dual_issues, total_retired, wall_cycles);
        $display("  Temps réel       = %0d ns @ 350 MHz | %.2f IPC | %.0f MIPS (%.2f milliard instr/s !)\n",
                 (wall_cycles * 1000) / 350, ipc, mips, mips / 1000.0);
        if (reduced_sum_r0 == 80200) pass_count = pass_count + 1;

        // =================================================================
        // BENCHMARK 2: L1 DATA CACHE HIT RATE TEST
        // Core 0 reads an 8-element RAM array (sum=360) 10 times -> expected 3600
        // Pass 1 = 8 L1 misses (4-cycle DRAM refill); Passes 2..10 = 72 L1 hits (1-cycle!) -> 90.0% L1 hit rate!
        // =================================================================
        clear_all();
        for (k = 0; k < 8; k = k + 1) dut.core0.dmem[k] = (k + 1) * 10; // 10+20+..+80 = 360

        // Core 0 program: outer loop 10 times, inner loop 8 loads
        dut.core0.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);  // R0 = total sum
        dut.core0.imem[1]  = enc(OP_MOVI, 3'd4, 3'd0, 3'd0, 18'd0);  // R4 = outer pass = 0
        // outer_loop (addr 2):
        dut.core0.imem[2]  = enc(OP_CMPI, 3'd0, 3'd4, 3'd0, 18'd10);
        dut.core0.imem[3]  = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd13); // done
        dut.core0.imem[4]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd0);  // R1 = idx = 0
        // inner_loop (addr 5):
        dut.core0.imem[5]  = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd8);
        dut.core0.imem[6]  = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd11); // next_outer
        dut.core0.imem[7]  = enc(OP_LOAD, 3'd2, 3'd1, 3'd0, 18'd0);  // R2 = L1[R1]
        dut.core0.imem[8]  = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0);  // sum += R2
        dut.core0.imem[9]  = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);  // idx++
        dut.core0.imem[10] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd5);
        // next_outer (addr 11):
        dut.core0.imem[11] = enc(OP_ADDI, 3'd4, 3'd4, 3'd0, 18'd1);  // pass++
        dut.core0.imem[12] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.core0.imem[13] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        // Other 3 cores halt immediately
        dut.core1.imem[0] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core2.imem[0] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.core3.imem[0] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);

        run_all();
        l1_rate = (100.0 * total_l1_hits) / (total_l1_hits + total_l1_misses);
        $display("[BENCHMARK 2] CACHE L1 MATÉRIEL (80 lectures RAM sur 10 passes) :");
        $display("  Somme totale = %0d (attendu 3600) [%s]", c0_r0, (c0_r0 == 3600) ? "OK" : "ERR");
        $display("  Cache L1     = %0d HITS (1 cycle) / %0d MISSES (4 cycles DRAM) -> %.1f%% L1 Hit Rate !",
                 total_l1_hits, total_l1_misses, l1_rate);
        if (c0_r0 == 3600 && total_l1_hits == 72 && total_l1_misses == 8) pass_count = pass_count + 1;

        $display("\n=== VERDICT SUPERSCALAIRE + CACHE L1 : %0d/2 PASS ===", pass_count);
        $finish;
    end
endmodule

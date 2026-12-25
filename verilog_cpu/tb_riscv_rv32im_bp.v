`timescale 1ns/1ps
// Benchmark: 5-Stage Pipelined RISC-V RV32IM WITHOUT vs WITH 64-Entry BTB + 2-Bit Branch Predictor!
module tb_riscv_rv32im_bp;
    reg clk = 0, rst = 1, bp_en = 0;
    wire halted, uart_tx_valid;
    wire [31:0] total_cycles, retired_instrs, bp_total, bp_correct, br_flushes, x10_a0, x11_a1;
    wire [7:0]  uart_tx_byte;

    always #1.43 clk = ~clk; // 350 MHz

    riscv_rv32im_bp dut (
        .clk(clk), .rst(rst), .bp_en(bp_en), .halted(halted),
        .total_cycles(total_cycles), .retired_instrs(retired_instrs),
        .bp_total(bp_total), .bp_correct(bp_correct), .br_flushes(br_flushes),
        .x10_a0(x10_a0), .x11_a1(x11_a1),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte)
    );

    integer cyc_off, cyc_on, fl_off, fl_on, ok_off, ok_on;
    real ipc_off, ipc_on, bp_acc, speedup;

    initial begin
        $display("=== BENCHMARK PRÉDICTEUR DE BRANCHEMENT 2-BIT + BTB 64 SUR RISC-V RV32IM ===");

        // ---- Run 1: BP OFF (Always Not-Taken) on rv32im_math.hex (primes<=100 + 10!) ----
        bp_en = 0; rst = 1;
        $readmemh("rv32im_math.hex", dut.imem);
        #4; rst = 0;
        wait(halted == 1'b1); #5;
        cyc_off = total_cycles; fl_off = br_flushes;
        ipc_off = (1.0 * retired_instrs) / total_cycles;
        ok_off  = (x10_a0 == 32'd25 && x11_a1 == 32'd3628800);
        $display("  BP OFF : %0d cycles | IPC = %.2f | Flush = %0d | primes=%0d, 10!=%0d [%s]",
                 cyc_off, ipc_off, fl_off, x10_a0, x11_a1, ok_off ? "OK" : "ERR");

        // ---- Run 2: BP ON (64-Entry BTB + 2-Bit Saturating BHT) on same binary ----
        bp_en = 1; rst = 1;
        $readmemh("rv32im_math.hex", dut.imem);
        #4; rst = 0;
        wait(halted == 1'b1); #5;
        cyc_on  = total_cycles; fl_on = br_flushes;
        ipc_on  = (1.0 * retired_instrs) / total_cycles;
        bp_acc  = (100.0 * bp_correct) / bp_total;
        speedup = (1.0 * cyc_off) / cyc_on;
        ok_on   = (x10_a0 == 32'd25 && x11_a1 == 32'd3628800);
        $display("  BP ON  : %0d cycles | IPC = %.2f | Flush = %0d | Précision BP = %.1f%% (%0d/%0d) | Gain = %.2fx [%s]",
                 cyc_on, ipc_on, fl_on, bp_acc, bp_correct, bp_total, speedup, ok_on ? "OK" : "ERR");

        $display("=== VERDICT RISC-V RV32IM + PRÉDICTEUR 2-BIT BTB : %s ===",
                 (ok_off && ok_on && cyc_on < cyc_off && fl_on < fl_off) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

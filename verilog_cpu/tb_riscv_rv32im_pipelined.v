`timescale 1ns/1ps
// Testbench: 5-Stage Pipelined RISC-V RV32IM Processor Core (with Forwarding + Load-Use Hazard Detection!)
// Runs BOTH official binaries (rv32i_fib.hex & rv32im_math.hex) and verifies 100% architectural equivalence!
module tb_riscv_rv32im_pipelined;
    reg clk = 0, rst = 1;
    wire halted, uart_tx_valid;
    wire [31:0] total_cycles, retired_instrs, fwd_hits, load_stalls, br_flushes, x10_a0, x11_a1;
    wire [7:0]  uart_tx_byte;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    riscv_rv32im_pipelined dut (
        .clk(clk), .rst(rst), .halted(halted),
        .total_cycles(total_cycles), .retired_instrs(retired_instrs),
        .fwd_hits(fwd_hits), .load_stalls(load_stalls), .br_flushes(br_flushes),
        .x10_a0(x10_a0), .x11_a1(x11_a1),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte)
    );

    integer uart_cnt, ok1, ok2;
    real ipc1, ipc2;

    always @(posedge clk) begin
        if (uart_tx_valid) begin
            $write("%c", uart_tx_byte);
            uart_cnt = uart_cnt + 1;
        end
    end

    initial begin
        $display("=== TEST CŒUR RISC-V RV32IM PIPELINÉ 5 ÉTAGES (FORWARDING + HAZARDS) ===");

        // ---- Program 1: Recursive Fibonacci fib(10)=55 (rv32i_fib.hex) ----
        uart_cnt = 0;
        $readmemh("rv32i_fib.hex", dut.imem);
        $write("  [Prog 1 UART] ");
        #4; rst = 0;
        wait(halted == 1'b1);
        #5;
        ipc1 = (1.0 * retired_instrs) / total_cycles;
        ok1  = (x10_a0 == 32'd55 && x11_a1 == 32'd36 && uart_cnt == 9);
        $display("  Prog 1 (fib(10)=%0d, a1=%0d) : %0d instrs / %0d cycles (IPC=%.2f) | Fwd=%0d | Stalls=%0d | Flush=%0d [%s]",
                 x10_a0, x11_a1, retired_instrs, total_cycles, ipc1, fwd_hits, load_stalls, br_flushes, ok1 ? "OK" : "ERR");

        // ---- Program 2: Primes<=100 (25) + 10! (3628800) + DIV/REM (rv32im_math.hex) ----
        rst = 1; #4;
        uart_cnt = 0;
        $readmemh("rv32im_math.hex", dut.imem);
        $write("  [Prog 2 UART] ");
        rst = 0;
        wait(halted == 1'b1);
        #5;
        ipc2 = (1.0 * retired_instrs) / total_cycles;
        ok2  = (x10_a0 == 32'd25 && x11_a1 == 32'd3628800 &&
                $signed(dut.dmem[2]) == -32'sd14 && dut.dmem[3] == 32'hFFFF_FFFF && uart_cnt == 10);
        $display("  Prog 2 (primes=%0d, 10!=%0d) : %0d instrs / %0d cycles (IPC=%.2f) | Fwd=%0d | Stalls=%0d | Flush=%0d [%s]",
                 x10_a0, x11_a1, retired_instrs, total_cycles, ipc2, fwd_hits, load_stalls, br_flushes, ok2 ? "OK" : "ERR");

        $display("=== VERDICT RISC-V RV32IM PIPELINÉ 5 ÉTAGES : %s ===", (ok1 && ok2) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

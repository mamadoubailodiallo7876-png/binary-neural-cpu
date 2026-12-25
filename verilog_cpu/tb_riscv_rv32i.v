`timescale 1ns/1ps
// Testbench: Standard RISC-V RV32I 32-bit CPU Core executing rv32i_fib.hex
// Verifies recursive fib(10)=55, bitwise/shift ops (a1=36), DMEM[0]=55, and UART "RV32I OK\n"!
module tb_riscv_rv32i;
    reg clk = 0, rst = 1;
    wire halted, uart_tx_valid;
    wire [31:0] total_cycles, pc, x10_a0, x11_a1;
    wire [7:0]  uart_tx_byte;

    always #1.43 clk = ~clk; // 350 MHz

    riscv_rv32i dut (
        .clk(clk), .rst(rst), .halted(halted),
        .total_cycles(total_cycles), .pc(pc),
        .x10_a0(x10_a0), .x11_a1(x11_a1),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte)
    );

    integer uart_cnt;
    always @(posedge clk) begin
        if (uart_tx_valid) begin
            $write("%c", uart_tx_byte);
            uart_cnt = uart_cnt + 1;
        end
    end

    initial begin
        uart_cnt = 0;
        $readmemh("rv32i_fib.hex", dut.imem);

        $display("=== TEST CŒUR STANDARD RISC-V RV32I (ISA OFFICIEL 32-BIT) ===");
        $write("  [RV32I UART] ");
        #4; rst = 0;
        wait(halted == 1'b1);
        #5;

        $display("  Fibonacci récursif fib(10) (ABI sp/ra/s0/a0) : a0 = %0d (attendu 55) | DMEM[0] = %0d",
                 x10_a0, dut.dmem[0]);
        $display("  Test ALU shifts/XOR (a1)                     : a1 = %0d (attendu 36)", x11_a1);
        $display("  Cycles totaux (177 appels récursifs + UART)  : %0d cycles (%0d ns @ 350 MHz)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("=== VERDICT CŒUR STANDARD RISC-V RV32I : %s ===",
                 (x10_a0 == 32'd55 && dut.dmem[0] == 32'd55 && x11_a1 == 32'd36 && uart_cnt == 9) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

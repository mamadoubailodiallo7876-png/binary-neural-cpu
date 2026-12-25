`timescale 1ns/1ps
// Testbench: Standard RISC-V RV32IM Processor Core (Official I + M Multiply/Divide Extension!)
module tb_riscv_rv32im;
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
        $readmemh("rv32im_math.hex", dut.imem);

        $display("=== TEST CŒUR STANDARD RISC-V RV32IM (EXTENSION M : MUL / DIV / REM) ===");
        $write("  [RV32IM UART] ");
        #4; rst = 0;
        wait(halted == 1'b1);
        #5;

        $display("  Nombres premiers <= 100 (via REM/MUL)  : a0 = %0d (attendu 25)", x10_a0);
        $display("  Factorielle 10! (via MUL)              : a1 = %0d (attendu 3628800)", x11_a1);
        $display("  DIV signé (-100/7) & DIV/0 (spec RV32) : %0d (att. -14) | 0x%08X (att. 0xFFFFFFFF)",
                 $signed(dut.dmem[2]), dut.dmem[3]);
        $display("  Cycles totaux                          : %0d cycles (%0d ns @ 350 MHz)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("=== VERDICT CŒUR STANDARD RISC-V RV32IM : %s ===",
                 (x10_a0 == 32'd25 && x11_a1 == 32'd3628800 &&
                  $signed(dut.dmem[2]) == -32'sd14 && dut.dmem[3] == 32'hFFFF_FFFF &&
                  uart_cnt == 10) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

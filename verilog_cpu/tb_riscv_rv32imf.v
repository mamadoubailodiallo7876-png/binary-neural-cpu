`timescale 1ns/1ps
// Testbench: Standard RISC-V RV32IMF Core (Integer + M + IEEE-754 Single-Precision FPU!)
module tb_riscv_rv32imf;
    reg clk = 0, rst = 1;
    wire halted, uart_tx_valid;
    wire [31:0] total_cycles, pc, x10_a0, f10_fa0, f11_fa1;
    wire [7:0]  uart_tx_byte;

    always #1.43 clk = ~clk; // 350 MHz

    riscv_rv32imf_core dut (
        .clk(clk), .rst(rst), .halted(halted),
        .total_cycles(total_cycles), .pc(pc),
        .x10_a0(x10_a0), .f10_fa0(f10_fa0), .f11_fa1(f11_fa1),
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
        $readmemh("rv32imf_float.hex", dut.imem);

        // Preload IEEE-754 FP32 constants in DMEM[0..5]
        dut.dmem[0] = 32'h4060_0000; //  3.5f
        dut.dmem[1] = 32'h4010_0000; //  2.25f
        dut.dmem[2] = 32'hBFE0_0000; // -1.75f
        dut.dmem[3] = 32'h4080_0000; //  4.0f
        dut.dmem[4] = 32'h4049_0FDB; //  3.1415927f (pi)
        dut.dmem[5] = 32'h4040_0000; //  3.0f       (r)

        $display("=== TEST CŒUR STANDARD RISC-V RV32IMF (I + M + FPU IEEE-754 FP32) ===");
        $write("  [RV32IMF UART] ");
        #4; rst = 0;
        wait(halted == 1'b1);
        #5;

        $display("  Produit scalaire FP32 (3.5*2.25 - 1.75*4.0 = 0.875) : fa0=0x%08X (att. 0x3F600000) | a0=0x%08X",
                 f10_fa0, x10_a0);
        $display("  Aire disque pi*3^2 (28.274334f)                     : fa1=0x%08X (att. 0x41E231D6) | DMEM[9]=0x%08X",
                 f11_fa1, dut.dmem[9]);
        $display("  Cycles totaux                                       : %0d cycles (%0d ns @ 350 MHz)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("=== VERDICT CŒUR STANDARD RISC-V RV32IMF : %s ===",
                 (f10_fa0 == 32'h3F60_0000 && x10_a0 == 32'h3F60_0000 &&
                  f11_fa1 == 32'h41E2_31D6 && dut.dmem[9] == 32'h41E2_31D6 &&
                  uart_cnt == 11) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

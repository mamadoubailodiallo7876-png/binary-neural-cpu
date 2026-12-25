`timescale 1ns/1ps
// Testbench: Unified Standard RISC-V RV32IMF + Quad-Tile 1,024-MAC NPU + Hardware VGA AI SoC!
module tb_soc_riscv_ai;
    reg clk = 0, rst = 1;
    wire halted, uart_tx_valid, vga_hsync, vga_vsync;
    wire [31:0] total_cycles, x10_a0, f10_fa0;
    wire [7:0]  uart_tx_byte;
    wire [3:0]  vga_r, vga_g, vga_b;

    always #1.43 clk = ~clk; // 350 MHz

    soc_riscv_ai dut (
        .clk(clk), .rst(rst), .halted(halted), .total_cycles(total_cycles),
        .x10_a0(x10_a0), .f10_fa0(f10_fa0),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte),
        .vga_hsync(vga_hsync), .vga_vsync(vga_vsync),
        .vga_r(vga_r), .vga_g(vga_g), .vga_b(vga_b)
    );

    reg [15:0] flat_A [0:1023];
    reg [15:0] flat_W [0:1023];
    reg [15:0] labels [0:15];
    integer    Y_lbl  [0:63];
    integer r, c, k, tile, idx, hits, uart_cnt;
    reg signed [15:0] w16;

    always @(posedge clk) begin
        if (uart_tx_valid) begin
            $write("%c", uart_tx_byte);
            uart_cnt = uart_cnt + 1;
        end
    end

    initial begin
        uart_cnt = 0;
        $readmemh("rv32imf_ai_soc.hex", dut.imem);
        $readmemh("soc_inputs.hex",     flat_A);
        $readmemh("soc_weights.hex",    flat_W);
        $readmemh("soc_labels.hex",     labels);

        // Preload FP32 constants: DMEM[100] = 64.0f (0x42800000), DMEM[101] = 1.5625f (0x3FC80000)
        dut.dmem[100] = 32'h4280_0000;
        dut.dmem[101] = 32'h3FC8_0000;

        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1) begin
                w16 = $signed(flat_W[k * 16 + c]) >>> 1;
                if (w16 > 127)       dut.sram_W[k][c] = 8'sd127;
                else if (w16 < -127) dut.sram_W[k][c] = -8'sd127;
                else                 dut.sram_W[k][c] = w16[7:0];
            end
        for (tile = 0; tile < 4; tile = tile + 1)
            for (r = 0; r < 16; r = r + 1) begin
                Y_lbl[tile * 16 + r] = labels[(r + tile * 3) % 16];
                for (k = 0; k < 64; k = k + 1) begin
                    if (tile == 0)      dut.sram_A0[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 1) dut.sram_A1[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 2) dut.sram_A2[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else                dut.sram_A3[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                end
            end

        $display("=== TEST SOC UNIFIÉ RISC-V RV32IMF + NPU 1 024-MAC + VGA + FPU IEEE-754 ===");
        $write("  [RV32IMF SoC UART] ");
        #4; rst = 0;
        wait(halted == 1'b1);
        #5;

        hits = 0;
        for (idx = 0; idx < 64; idx = idx + 1)
            if (dut.dmem[idx] == Y_lbl[idx]) hits = hits + 1;

        $display("  64 chiffres reconnus par NPU 1024-MAC via RISC-V : %0d/64 | FP32 fa0=0x%08X (100.0f)", hits, f10_fa0);
        $display("  Cycles totaux (RV32IMF + NPU 1024-MAC + VGA + FP32 + UART) : %0d cycles (%0d ns @ 350 MHz)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("=== VERDICT SOC UNIFIÉ RISC-V RV32IMF + NPU 1024-MAC : %s ===",
                 (hits == 64 && f10_fa0 == 32'h42C8_0000 && uart_cnt == 12) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

`timescale 1ns/1ps
// Testbench for Complete Quad-Tile 1,024-MAC INT8 AI SoC (soc_ai_chip_quad.v)
// Loads real PyTorch 0-9 weights + 64 noisy digits into 4-channel DMA SRAM,
// boots compiled quad_soc_firmware.hex, wakes on NPU_DONE IRQ, and verifies all 64 DMEM predictions!
module tb_soc_ai_chip_quad;
    reg clk = 0, rst = 1;
    wire cpu_halted, npu_busy, npu_done;
    wire [31:0] total_cycles, npu_cycles, cpu_r0, cpu_r1, cpu_r2, npu_argmax_class;
    wire signed [31:0] npu_argmax_val;
    wire uart_tx_valid;
    wire [7:0] uart_tx_byte;
    wire fb_pixel_we, fb_digit_we, fb_clear_pulse;
    wire [7:0] fb_pixel_xy;
    wire [3:0] fb_pixel_color, fb_digit_val;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    soc_ai_chip_quad dut (
        .clk(clk), .rst(rst),
        .cpu_halted(cpu_halted), .npu_busy(npu_busy), .npu_done(npu_done),
        .total_cycles(total_cycles), .npu_cycles(npu_cycles),
        .cpu_r0(cpu_r0), .cpu_r1(cpu_r1), .cpu_r2(cpu_r2),
        .npu_argmax_class(npu_argmax_class), .npu_argmax_val(npu_argmax_val),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte),
        .fb_pixel_we(fb_pixel_we), .fb_pixel_xy(fb_pixel_xy), .fb_pixel_color(fb_pixel_color),
        .fb_digit_we(fb_digit_we), .fb_digit_val(fb_digit_val), .fb_clear_pulse(fb_clear_pulse)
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
        $readmemh("quad_soc_firmware.hex", dut.imem);
        $readmemh("soc_inputs.hex",  flat_A);
        $readmemh("soc_weights.hex", flat_W);
        $readmemh("soc_labels.hex",  labels);

        // Load quantized INT8 weights into SoC shared weight SRAM
        for (k = 0; k < 64; k = k + 1) begin
            for (c = 0; c < 16; c = c + 1) begin
                w16 = $signed(flat_W[k * 16 + c]) >>> 1;
                if (w16 > 127)       dut.sram_W[k][c] = 8'sd127;
                else if (w16 < -127) dut.sram_W[k][c] = -8'sd127;
                else                 dut.sram_W[k][c] = w16[7:0];
            end
        end

        // Load 64 noisy digits into 4-channel DMA SRAM (A0..A3)
        for (tile = 0; tile < 4; tile = tile + 1) begin
            for (r = 0; r < 16; r = r + 1) begin
                Y_lbl[tile * 16 + r] = labels[(r + tile * 3) % 16];
                for (k = 0; k < 64; k = k + 1) begin
                    if (tile == 0)      dut.sram_A0[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 1) dut.sram_A1[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 2) dut.sram_A2[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else                dut.sram_A3[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                end
            end
        end

        $display("=== TEST SOC IA COMPLET QUAD-TILE 1 024-MAC + DMA 4 CANAUX + IRQ ===");
        $write("  [UART TX] ");
        #4; rst = 0;

        wait(cpu_halted == 1'b1);
        #5;

        hits = 0;
        for (idx = 0; idx < 64; idx = idx + 1) begin
            if (dut.dmem[idx] == Y_lbl[idx]) hits = hits + 1;
        end

        $display("  Cycles totaux (Boot+DMA+NPU+IRQ+64xArgmax+UART) : %0d cycles (%0d ns @ 350 MHz)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("  Cycles NPU actifs (4x16x16 = 1 024 MACs)        : %0d cycles", npu_cycles);
        $display("  Précision 64 chiffres en DMEM[0..63]            : %0d/64 [%s]",
                 hits, (hits == 64) ? "OK" : "ERR");
        $display("  IRQs traitées (R3)                              : %0d | UART octets : %0d",
                 dut.regs[3], uart_cnt);
        $display("=== VERDICT SOC QUAD-TILE 1024-MAC : %s ===",
                 (hits == 64 && dut.regs[3] == 1 && uart_cnt >= 9) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

`timescale 1ns/1ps
// Testbench: 2-Layer Deep Neural Network (MLP 64 -> 16 ReLU -> 10) in Mini-C on Quad-Tile 1,024-MAC SoC!
// Runs 64 unseen noisy & 2D-shifted digits through BOTH layers via Hardware INT32->INT8 Re-Quantizer!
module tb_soc_deep_mlp;
    reg clk = 0, rst = 1;
    wire cpu_halted, npu_busy, npu_done;
    wire [31:0] total_cycles, npu_cycles, cpu_r0, cpu_r1, cpu_r2, npu_argmax_class;
    wire signed [31:0] npu_argmax_val;
    wire uart_tx_valid;
    wire [7:0] uart_tx_byte;
    wire fb_pixel_we, fb_digit_we, fb_clear_pulse;
    wire [7:0] fb_pixel_xy;
    wire [3:0] fb_pixel_color, fb_digit_val;

    wire hsync, vsync, display_en, frame_done;
    wire [3:0] vga_r, vga_g, vga_b;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    soc_ai_chip_quad u_soc (
        .clk(clk), .rst(rst),
        .cpu_halted(cpu_halted), .npu_busy(npu_busy), .npu_done(npu_done),
        .total_cycles(total_cycles), .npu_cycles(npu_cycles),
        .cpu_r0(cpu_r0), .cpu_r1(cpu_r1), .cpu_r2(cpu_r2),
        .npu_argmax_class(npu_argmax_class), .npu_argmax_val(npu_argmax_val),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte),
        .fb_pixel_we(fb_pixel_we), .fb_pixel_xy(fb_pixel_xy), .fb_pixel_color(fb_pixel_color),
        .fb_digit_we(fb_digit_we), .fb_digit_val(fb_digit_val), .fb_clear_pulse(fb_clear_pulse)
    );

    vga_framebuffer u_vga (
        .clk(clk), .rst(rst),
        .pixel_we(fb_pixel_we), .pixel_xy(fb_pixel_xy), .pixel_color(fb_pixel_color),
        .digit_we(fb_digit_we), .digit_val(fb_digit_val), .clear_pulse(fb_clear_pulse),
        .hsync(hsync), .vsync(vsync), .display_en(display_en), .frame_done(frame_done),
        .vga_r(vga_r), .vga_g(vga_g), .vga_b(vga_b)
    );

    reg [7:0] flat_X  [0:4095]; // 64 images x 64 pixels (INT8)
    reg [7:0] flat_W1 [0:1023]; // 64 x 16 (INT8)
    reg [7:0] flat_W2 [0:255];  // 16 x 16 (INT8)
    reg [7:0] labels  [0:63];

    integer r, c, k, tile, idx, hits, uart_cnt;

    always @(posedge clk) begin
        if (uart_tx_valid) begin
            $write("%c", uart_tx_byte);
            uart_cnt = uart_cnt + 1;
        end
    end

    initial begin
        uart_cnt = 0;
        $readmemh("deep_mlp_app.hex", u_soc.imem);
        $readmemh("mlp_inputs64.hex", flat_X);
        $readmemh("mlp_w1.hex",       flat_W1);
        $readmemh("mlp_w2.hex",       flat_W2);
        $readmemh("mlp_labels64.hex", labels);

        // Load Layer 1 weights W1 [64x16] into Bank 0, Layer 2 weights W2 [16x16] into Bank 1
        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                u_soc.sram_W[k][c] = flat_W1[k * 16 + c];
        for (k = 0; k < 16; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                u_soc.sram_W2[k][c] = flat_W2[k * 16 + c];

        // Load 64 unseen noisy & 2D-shifted digits into 4-channel DMA SRAM (A0..A3)
        for (tile = 0; tile < 4; tile = tile + 1) begin
            for (r = 0; r < 16; r = r + 1) begin
                for (k = 0; k < 64; k = k + 1) begin
                    if (tile == 0)      u_soc.sram_A0[r][k] = flat_X[(tile * 16 + r) * 64 + k];
                    else if (tile == 1) u_soc.sram_A1[r][k] = flat_X[(tile * 16 + r) * 64 + k];
                    else if (tile == 2) u_soc.sram_A2[r][k] = flat_X[(tile * 16 + r) * 64 + k];
                    else                u_soc.sram_A3[r][k] = flat_X[(tile * 16 + r) * 64 + k];
                end
            end
        end

        $display("=== TEST DEEP LEARNING 2 COUCHES (MLP 64->16 ReLU->10) EN MINI-C SUR SOC QUAD-TILE ===");
        $write("  [UART TX] ");
        #4; rst = 0;
        wait(cpu_halted == 1'b1);
        #5;

        hits = 0;
        for (idx = 0; idx < 64; idx = idx + 1) begin
            if (u_soc.dmem[idx] == labels[idx]) hits = hits + 1;
        end

        $display("  Inférence Deep MLP 2 couches (163 840 MACs) + 64xArgmax + VGA : %0d cycles (%0d ns @ 350 MHz)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("  Précision sur 64 chiffres INÉDITS bruités + décalés 2D        : %0d/64 (%.1f%%)",
                 hits, (100.0 * hits) / 64.0);
        $display("=== VERDICT DEEP MLP 2 COUCHES SUR SOC QUAD-TILE : %s ===",
                 (hits >= 60 && uart_cnt == 13) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

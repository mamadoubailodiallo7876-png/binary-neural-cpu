`timescale 1ns/1ps
// Testbench: Executes Mini-C compiled ROM (ai_app.c -> ai_app.hex) on the Quad-Tile 1,024-MAC SoC + VGA!
module tb_minic_soc;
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

    always #1.43 clk = ~clk;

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

    reg [15:0] flat_A [0:1023];
    reg [15:0] flat_W [0:1023];
    reg [15:0] labels [0:15];
    integer r, c, k, tile, idx, hits, exp_sum, uart_cnt;
    reg signed [15:0] w16;

    always @(posedge clk) begin
        if (uart_tx_valid) begin
            $write("%c", uart_tx_byte);
            uart_cnt = uart_cnt + 1;
        end
    end

    initial begin
        uart_cnt = 0;
        $readmemh("ai_app.hex", u_soc.imem);
        $readmemh("soc_inputs.hex",  flat_A);
        $readmemh("soc_weights.hex", flat_W);
        $readmemh("soc_labels.hex",  labels);

        for (k = 0; k < 64; k = k + 1) begin
            for (c = 0; c < 16; c = c + 1) begin
                w16 = $signed(flat_W[k * 16 + c]) >>> 1;
                if (w16 > 127)       u_soc.sram_W[k][c] = 8'sd127;
                else if (w16 < -127) u_soc.sram_W[k][c] = -8'sd127;
                else                 u_soc.sram_W[k][c] = w16[7:0];
            end
        end
        for (tile = 0; tile < 4; tile = tile + 1) begin
            for (r = 0; r < 16; r = r + 1) begin
                for (k = 0; k < 64; k = k + 1) begin
                    if (tile == 0)      u_soc.sram_A0[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 1) u_soc.sram_A1[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 2) u_soc.sram_A2[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else                u_soc.sram_A3[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                end
            end
        end

        $display("=== TEST COMPILATEUR MINI-C (ai_app.c -> ASM -> HEX -> SOC QUAD-TILE + VGA) ===");
        $write("  [UART TX] ");
        #4; rst = 0;
        wait(cpu_halted == 1'b1);
        #5;

        hits = 0; exp_sum = 0;
        for (idx = 0; idx < 16; idx = idx + 1) begin
            exp_sum = exp_sum + labels[idx];
            if (u_soc.dmem[idx] == labels[idx]) hits = hits + 1;
        end

        $display("  Cycles totaux (Mini-C -> NPU -> while 16x -> VGA -> if/else -> UART) : %0d cycles", total_cycles);
        $display("  DMEM[0..15] prédictions : %0d/16 | Somme DMEM[20] : %0d (attendu %0d) | VRAM(2,2) : %0d",
                 hits, u_soc.dmem[20], exp_sum, u_vga.vram[8'h22]);
        $display("=== VERDICT MINI-C -> SOC QUAD-TILE + VGA : %s ===",
                 (hits == 16 && u_soc.dmem[20] == exp_sum && u_vga.vram[8'h22] == 4'd5 && uart_cnt == 13) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

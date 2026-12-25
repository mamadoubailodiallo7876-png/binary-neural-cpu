`timescale 1ns/1ps
// Testbench: Quad-Tile 1,024-MAC AI SoC + Synthesizable Hardware VGA/Framebuffer Controller
// Verifies MMIO 0xFE (5x7 hardware digit blitter), MMIO 0xFD (pixel write), VGA HSYNC/VSYNC/RGB444 scanout,
// and exports a real PPM image (soc_vga_frame.ppm) directly from the VGA RGB pins!
module tb_vga_framebuffer;
    reg clk = 0, rst = 1;
    wire cpu_halted, npu_busy, npu_done;
    wire [31:0] total_cycles, npu_cycles, cpu_r0, cpu_r1, cpu_r2, npu_argmax_class;
    wire signed [31:0] npu_argmax_val;
    wire uart_tx_valid;
    wire [7:0] uart_tx_byte;
    wire fb_pixel_we, fb_digit_we, fb_clear_pulse;
    wire [7:0] fb_pixel_xy;
    wire [3:0] fb_pixel_color, fb_digit_val;

    // VGA outputs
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
    reg [11:0] captured_frame [0:255];
    integer    cap_idx, hsync_pulses, vsync_pulses;
    reg        prev_hsync, prev_vsync, capturing;

    integer r, c, k, tile, y, x, green_px, gold_px, fd;
    reg signed [15:0] w16;

    always @(posedge clk) begin
        if (capturing) begin
            if (prev_hsync && !hsync) hsync_pulses = hsync_pulses + 1;
            if (prev_vsync && !vsync) vsync_pulses = vsync_pulses + 1;
            if (display_en && cap_idx < 256) begin
                captured_frame[cap_idx] = {vga_r, vga_g, vga_b};
                cap_idx = cap_idx + 1;
            end
        end
        prev_hsync <= hsync;
        prev_vsync <= vsync;
    end

    initial begin
        capturing = 0; cap_idx = 0; hsync_pulses = 0; vsync_pulses = 0;
        prev_hsync = 1; prev_vsync = 1;

        $readmemh("vga_soc_firmware.hex", u_soc.imem);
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

        #4; rst = 0;
        wait(cpu_halted == 1'b1);

        // Wait for end of current VGA frame, arm capture at negedge right before pixel (0,0)
        wait(frame_done == 1'b1);
        @(negedge clk);
        capturing = 1;
        wait(frame_done == 1'b0);
        wait(frame_done == 1'b1);
        @(negedge clk);
        capturing = 0;

        // Export captured VGA frame to PPM image file + count pixels
        green_px = 0; gold_px = 0;
        fd = $fopen("soc_vga_frame.ppm", "w");
        $fwrite(fd, "P3\n16 16\n15\n");

        $display("=== TEST CONTRÔLEUR GRAPHIQUE VGA / FRAMEBUFFER MATÉRIEL ===");
        $display("  Chiffre prédit par le NPU : %0d (attendu %0d) -> affiché sur VGA 16x16 :", cpu_r0, labels[0]);
        for (y = 0; y < 16; y = y + 1) begin
            $write("    ");
            for (x = 0; x < 16; x = x + 1) begin
                $fwrite(fd, "%0d %0d %0d ",
                        captured_frame[y*16+x][11:8],
                        captured_frame[y*16+x][7:4],
                        captured_frame[y*16+x][3:0]);
                if (captured_frame[y*16+x] == 12'h0F6) begin
                    $write("##"); green_px = green_px + 1;
                end else if (captured_frame[y*16+x] == 12'hFD0) begin
                    $write("**"); gold_px = gold_px + 1;
                end else if (captured_frame[y*16+x] == 12'h113) begin
                    $write("..");
                end else begin
                    $write("  ");
                end
            end
            $write("\n");
            $fwrite(fd, "\n");
        end
        $fclose(fd);

        $display("  Pixels capturés sur broches RGB : %0d/256 | HSYNC: %0d | VSYNC: %0d",
                 cap_idx, hsync_pulses, vsync_pulses);
        $display("  Pixels glyphe vert: %0d | Pixel marqueur or (2,2): %0d | Export: soc_vga_frame.ppm",
                 green_px, gold_px);
        $display("=== VERDICT CONTRÔLEUR VGA / FRAMEBUFFER : %s ===",
                 (cpu_r0 == labels[0] && cap_idx == 256 && hsync_pulses >= 22 && vsync_pulses == 1 && green_px >= 10 && gold_px == 1) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

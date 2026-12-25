// Synthesizable Hardware VGA / Framebuffer Graphics Controller (16x16 VRAM + 5x7 Digit Blitter)
// Connects directly to soc_ai_chip_quad MMIO bus (0xFD=PIXEL, 0xFE=DIGIT, 0xFF=CLEAR).
// Generates real VGA HSYNC / VSYNC / DISPLAY_EN / RGB444 scanout signals.

module vga_framebuffer (
    input  wire       clk,
    input  wire       rst,
    // MMIO write interface from SoC
    input  wire       pixel_we,
    input  wire [7:0] pixel_xy,      // {y[3:0], x[3:0]}
    input  wire [3:0] pixel_color,   // 4-bit palette index
    input  wire       digit_we,
    input  wire [3:0] digit_val,     // 0..9 hardware 5x7 glyph blitter
    input  wire       clear_pulse,
    // VGA Hardware Scanout Outputs
    output wire       hsync,
    output wire       vsync,
    output wire       display_en,
    output reg        frame_done,
    output wire [3:0] vga_r,
    output wire [3:0] vga_g,
    output wire [3:0] vga_b
);
    // Compact VGA timing (16x16 active + porch/sync for fast RTL simulation & FPGA scanout)
    // H: 0..15 active, 16..17 front porch, 18..20 HSYNC, 21..23 back porch (24 clocks/line)
    // V: 0..15 active, 16..17 front porch, 18..19 VSYNC, 20..21 back porch (22 lines/frame)
    localparam H_ACTIVE = 5'd16;
    localparam H_SYNC_S = 5'd18;
    localparam H_SYNC_E = 5'd20;
    localparam H_TOTAL  = 5'd24;

    localparam V_ACTIVE = 5'd16;
    localparam V_SYNC_S = 5'd18;
    localparam V_SYNC_E = 5'd19;
    localparam V_TOTAL  = 5'd22;

    reg [4:0] h_cnt;
    reg [4:0] v_cnt;

    // 16x16 x 4-bit On-Chip Video RAM (256 pixels)
    reg [3:0] vram [0:255];

    // Hardware 5x7 Font ROM for digits 0..9 (35 bits per digit, row-major MSB first)
    function [34:0] digit_bitmap;
        input [3:0] d;
        begin
            case (d)
                4'd0: digit_bitmap = 35'b01110_10001_10011_10101_11001_10001_01110;
                4'd1: digit_bitmap = 35'b00100_01100_00100_00100_00100_00100_01110;
                4'd2: digit_bitmap = 35'b01110_10001_00001_00110_01000_10000_11111;
                4'd3: digit_bitmap = 35'b11110_00001_00001_01110_00001_00001_11110;
                4'd4: digit_bitmap = 35'b00010_00110_01010_10010_11111_00010_00010;
                4'd5: digit_bitmap = 35'b11111_10000_11110_00001_00001_10001_01110;
                4'd6: digit_bitmap = 35'b01110_10000_11110_10001_10001_10001_01110;
                4'd7: digit_bitmap = 35'b11111_00001_00010_00100_01000_01000_01000;
                4'd8: digit_bitmap = 35'b01110_10001_10001_01110_10001_10001_01110;
                4'd9: digit_bitmap = 35'b01110_10001_10001_01111_00001_00010_01100;
                default: digit_bitmap = 35'd0;
            endcase
        end
    endfunction

    // 4-bit palette -> RGB444 DAC lookup
    function [11:0] palette_rgb;
        input [3:0] idx;
        begin
            case (idx)
                4'd0:  palette_rgb = 12'h000; // Black
                4'd1:  palette_rgb = 12'h113; // Dark Navy (border)
                4'd2:  palette_rgb = 12'h0F6; // Emerald Green (AI digit)
                4'd3:  palette_rgb = 12'h0EF; // Cyan
                4'd4:  palette_rgb = 12'hF44; // Red (marker)
                4'd5:  palette_rgb = 12'hFD0; // Gold / Yellow
                4'd6:  palette_rgb = 12'hFFF; // White
                default: palette_rgb = 12'h88F;
            endcase
        end
    endfunction

    integer idx, gx, gy;
    reg [34:0] bmp;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            h_cnt      <= 5'd0;
            v_cnt      <= 5'd0;
            frame_done <= 1'b0;
            for (idx = 0; idx < 256; idx = idx + 1)
                vram[idx] <= 4'd0;
        end else begin
            // ---- VGA Timing Counters ----
            frame_done <= 1'b0;
            if (h_cnt == H_TOTAL - 5'd1) begin
                h_cnt <= 5'd0;
                if (v_cnt == V_TOTAL - 5'd1) begin
                    v_cnt      <= 5'd0;
                    frame_done <= 1'b1;
                end else begin
                    v_cnt <= v_cnt + 5'd1;
                end
            end else begin
                h_cnt <= h_cnt + 5'd1;
            end

            // ---- MMIO VRAM Operations ----
            if (clear_pulse) begin
                for (idx = 0; idx < 256; idx = idx + 1)
                    vram[idx] <= 4'd0;
            end else if (digit_we) begin
                // Draw subtle border + centered 5x7 digit glyph at (x=5..9, y=4..10)
                bmp = digit_bitmap(digit_val);
                for (idx = 0; idx < 256; idx = idx + 1) begin
                    if (idx < 16 || idx >= 240 || (idx % 16) == 0 || (idx % 16) == 15)
                        vram[idx] <= 4'd1; // Navy border
                    else
                        vram[idx] <= 4'd0;
                end
                for (gy = 0; gy < 7; gy = gy + 1) begin
                    for (gx = 0; gx < 5; gx = gx + 1) begin
                        if (bmp[34 - (gy * 5 + gx)])
                            vram[(gy + 4) * 16 + (gx + 5)] <= 4'd2; // Emerald Green
                    end
                end
            end else if (pixel_we) begin
                vram[pixel_xy] <= pixel_color;
            end
        end
    end

    assign display_en = (h_cnt < H_ACTIVE) && (v_cnt < V_ACTIVE);
    assign hsync      = ~((h_cnt >= H_SYNC_S) && (h_cnt <= H_SYNC_E));
    assign vsync      = ~((v_cnt >= V_SYNC_S) && (v_cnt <= V_SYNC_E));

    wire [7:0]  scan_addr = {v_cnt[3:0], h_cnt[3:0]};
    wire [11:0] rgb_out   = display_en ? palette_rgb(vram[scan_addr]) : 12'h000;
    assign vga_r = rgb_out[11:8];
    assign vga_g = rgb_out[7:4];
    assign vga_b = rgb_out[3:0];
endmodule

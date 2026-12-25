`timescale 1ns/1ps
// Testbench for 1,024-MAC Quad-Tile INT8 NPU Cluster (2,048 ops/cycle -> 4.10 TOPS peak @ 2 GHz!)
// Classifies a batch of 64 noisy 8x8 digits (0..9) in ONE SINGLE HARDWARE PASS (131,072 MAC ops)!
module tb_npu_quad_tile_int8;
    reg clk = 0, rst = 1, clear_acc = 0, en = 0, relu_en = 1;
    reg [127:0] a0_flat, a1_flat, a2_flat, a3_flat, b_shared_flat;
    wire [31:0] active_cycles;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    npu_quad_tile_int8 dut (
        .clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en), .relu_en(relu_en),
        .a0_flat(a0_flat), .a1_flat(a1_flat), .a2_flat(a2_flat), .a3_flat(a3_flat),
        .b_shared_flat(b_shared_flat), .active_cycles(active_cycles)
    );

    reg [15:0] flat_A [0:1023];
    reg [15:0] flat_W [0:1023];
    reg [15:0] labels [0:15];

    reg signed [7:0] X_batch [0:63][0:63]; // 64 images x 64 pixels
    reg signed [7:0] W_int8  [0:63][0:15]; // 64 x 16 INT8 quantized weights
    integer          Y_lbl   [0:63];

    integer r, c, k, t, tile, hits, best_c;
    reg signed [31:0] val, best_v;
    reg signed [15:0] w16;
    real opc, gops_fpga, tops_asic, m_img_s;

    initial begin
        $readmemh("soc_inputs.hex",  flat_A);
        $readmemh("soc_weights.hex", flat_W);
        $readmemh("soc_labels.hex",  labels);

        // Quantize weights from INT16 -> INT8 (divide by 2, clamp [-127, 127])
        for (k = 0; k < 64; k = k + 1) begin
            for (c = 0; c < 16; c = c + 1) begin
                w16 = $signed(flat_W[k * 16 + c]) >>> 1;
                if (w16 > 127)       W_int8[k][c] = 8'sd127;
                else if (w16 < -127) W_int8[k][c] = -8'sd127;
                else                 W_int8[k][c] = w16[7:0];
            end
        end

        // Build 64-image batch across the 4 tiles (4 x 16 noisy digits)
        for (tile = 0; tile < 4; tile = tile + 1) begin
            for (r = 0; r < 16; r = r + 1) begin
                Y_lbl[tile * 16 + r] = labels[(r + tile * 3) % 16];
                for (k = 0; k < 64; k = k + 1) begin
                    X_batch[tile * 16 + r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                end
            end
        end

        #4; rst = 0;
        @(negedge clk);
        clear_acc = 1; en = 0;
        a0_flat = 0; a1_flat = 0; a2_flat = 0; a3_flat = 0; b_shared_flat = 0;
        @(posedge clk);
        @(negedge clk);
        clear_acc = 0; en = 1;

        // Stream 64 images across 4 tiles simultaneously (K=64 + 30 systolic wave cycles = 94 cycles!)
        for (t = 0; t < 94; t = t + 1) begin
            for (r = 0; r < 16; r = r + 1) begin
                a0_flat[r*8 +: 8] = (t >= r && (t - r) < 64) ? X_batch[0*16 + r][t - r] : 8'sd0;
                a1_flat[r*8 +: 8] = (t >= r && (t - r) < 64) ? X_batch[1*16 + r][t - r] : 8'sd0;
                a2_flat[r*8 +: 8] = (t >= r && (t - r) < 64) ? X_batch[2*16 + r][t - r] : 8'sd0;
                a3_flat[r*8 +: 8] = (t >= r && (t - r) < 64) ? X_batch[3*16 + r][t - r] : 8'sd0;
            end
            for (c = 0; c < 16; c = c + 1) begin
                b_shared_flat[c*8 +: 8] = (t >= c && (t - c) < 64) ? W_int8[t - c][c] : 8'sd0;
            end
            @(posedge clk);
            @(negedge clk);
        end
        en = 0;

        // Check all 64 predictions across all 4 tiles!
        hits = 0;
        for (tile = 0; tile < 4; tile = tile + 1) begin
            for (r = 0; r < 16; r = r + 1) begin
                best_c = 0; best_v = -32'sd1;
                for (c = 0; c < 10; c = c + 1) begin
                    if (tile == 0)      val = dut.tile0.out[r][c];
                    else if (tile == 1) val = dut.tile1.out[r][c];
                    else if (tile == 2) val = dut.tile2.out[r][c];
                    else                val = dut.tile3.out[r][c];
                    if (val > best_v) begin best_v = val; best_c = c; end
                end
                if (best_c == Y_lbl[tile * 16 + r]) hits = hits + 1;
            end
        end

        // 4 tiles x (2 * 16 * 16 * 64) = 131,072 MAC ops in 94 cycles!
        opc       = 131072.0 / active_cycles;
        gops_fpga = (opc * 350.0) / 1000.0;
        tops_asic = (opc * 2.0)   / 1000.0;
        m_img_s   = (64.0 * 350.0) / active_cycles; // Million images/sec @ 350 MHz

        $display("=== CLUSTER NPU QUAD-TILE INT8 (4 x 16x16 = 1 024 MAC PARALLÈLES !) ===\n");
        $display("  Batch traité en 1 passe : 64 chiffres 0-9 bruités -> %0d/64 reconnus (%.1f%%) [%s]",
                 hits, (100.0 * hits) / 64.0, (hits == 64) ? "OK" : "ERR");
        $display("  Opérations MAC          : 131 072 ops en %0d cycles (%0d ns @ 350 MHz !)",
                 active_cycles, (active_cycles * 1000) / 350);
        $display("  Débit soutenu           : %.1f ops/cycle -> %.1f GOPS (%.2f TOPS) @ 350 MHz FPGA",
                 opc, gops_fpga, gops_fpga / 1000.0);
        $display("  Projection silicium 2GHz: %.2f TOPS soutenu (pic 4.10 TOPS — niveau Google Coral TPU !)",
                 tops_asic);
        $display("  Cadence d'inférence     : %.1f MILLIONS d'images/seconde @ 350 MHz !", m_img_s);
        $display("\n=== VERDICT QUAD-TILE 1024-MAC INT8 NPU : %s ===", (hits == 64) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

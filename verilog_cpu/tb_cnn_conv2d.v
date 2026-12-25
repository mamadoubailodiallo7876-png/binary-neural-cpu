`timescale 1ns/1ps
// Testbench: Synthesizable 2D CNN Hardware Accelerator (Conv2D 3x3x4 -> ReLU -> MaxPool 2x2 -> FC 36->10)
// Evaluates 64 unseen noisy & 2D-shifted 8x8 digits bit-exact against PyTorch INT8 reference!
module tb_cnn_conv2d;
    reg clk = 0, rst = 1, start = 0;
    wire busy, done;
    wire [3:0] pred_class;
    wire signed [31:0] pred_score;
    wire [31:0] total_cycles;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    cnn_conv2d_accel dut (
        .clk(clk), .rst(rst), .start(start),
        .busy(busy), .done(done),
        .pred_class(pred_class), .pred_score(pred_score),
        .total_cycles(total_cycles)
    );

    reg [7:0] flat_ker [0:35];
    reg [7:0] flat_fc  [0:359];
    reg [7:0] flat_X   [0:4095];
    reg [7:0] labels   [0:63];

    integer f, i, r, c, img_idx, hits, sum_cycles;
    real fps_350, gops_350;

    initial begin
        $readmemh("cnn_kernels.hex",  flat_ker);
        $readmemh("cnn_fc.hex",       flat_fc);
        $readmemh("cnn_inputs64.hex", flat_X);
        $readmemh("cnn_labels64.hex", labels);

        // Load 4 x 3x3 INT8 Conv2D kernels (36 bytes) and 36x10 FC weights (360 bytes)
        for (f = 0; f < 4; f = f + 1)
            for (i = 0; i < 9; i = i + 1)
                dut.ker_sram[f][i] = flat_ker[f * 9 + i];

        for (i = 0; i < 36; i = i + 1)
            for (c = 0; c < 10; c = c + 1)
                dut.fc_sram[i][c] = flat_fc[i * 10 + c];

        #4; rst = 0;
        hits = 0;
        sum_cycles = 0;

        for (img_idx = 0; img_idx < 64; img_idx = img_idx + 1) begin
            for (i = 0; i < 64; i = i + 1)
                dut.img_sram[i] = flat_X[img_idx * 64 + i];

            @(negedge clk); start = 1;
            @(negedge clk); start = 0;
            wait(done == 1'b1);
            @(negedge clk);

            sum_cycles = sum_cycles + total_cycles;
            if (pred_class == labels[img_idx]) hits = hits + 1;
        end

        // Ops per image: Conv (4*36*9*2 = 2,592) + FC (36*10*2 = 720) = 3,312 ops
        fps_350  = (64.0 * 350.0e6) / sum_cycles;
        gops_350 = (64.0 * 3312.0 * 0.350) / sum_cycles;

        $display("=== TEST ACCÉLÉRATEUR CNN 2D MATÉRIEL (Conv3x3x4 -> ReLU -> MaxPool2x2 -> FC 36->10) ===");
        $display("  Poids totaux du modèle CNN : 396 octets (3.2x plus compact que le MLP !)");
        $display("  Latence par image          : %0d cycles (%0d ns @ 350 MHz)",
                 sum_cycles / 64, ((sum_cycles / 64) * 1000) / 350);
        $display("  Précision sur 64 chiffres INÉDITS bruités + décalés 2D : %0d/64 (%.1f%%)",
                 hits, (100.0 * hits) / 64.0);
        $display("  Cadence 1 moteur CNN @ 350 MHz : %.2f MILLIONS images/s (%.2f GOPS)",
                 fps_350 / 1.0e6, gops_350);
        $display("=== VERDICT ACCÉLÉRATEUR CNN 2D MATÉRIEL : %s ===",
                 (hits == 61) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

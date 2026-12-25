`timescale 1ns/1ps
// Testbench for 16x16 Systolic Array NPU (256 parallel MAC PEs = 512 ops/cycle!)
// Benchmark 1: 16x16 x 16x16 Signed Matrix Multiply (8,192 ops)
// Benchmark 2: Full 2-Layer Neural Network Inference: H = ReLU(X[16x64] * W1[64x16]) -> Y = ReLU(H * W2[16x16])
//              Total = 40,960 MAC ops + 512 hardware ReLUs!
module tb_soc_npu_16x16;
    reg clk = 0;
    reg rst = 1;
    reg clear_acc = 0;
    reg en = 0;
    reg relu_en = 0;
    reg [255:0] a_vec_flat;
    reg [255:0] b_vec_flat;
    wire [31:0] active_cycles;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    npu_systolic_16x16 dut (
        .clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en), .relu_en(relu_en),
        .a_vec_flat(a_vec_flat), .b_vec_flat(b_vec_flat),
        .active_cycles(active_cycles)
    );

    reg signed [15:0] A   [0:15][0:63];
    reg signed [15:0] W1  [0:63][0:15];
    reg signed [15:0] W2  [0:15][0:15];
    reg signed [15:0] H   [0:15][0:15];
    reg signed [31:0] refC[0:15][0:15];

    integer r, c, k, t, errors, pass_count;
    integer cyc1, cyc2, total_cyc;
    real opc, gops_fpga, tops_asic;

    task run_systolic;
        input integer K_dim;
        input integer use_relu;
        input integer use_H_W2;
        reg signed [15:0] val_a, val_b;
        begin
            // Compute exact reference
            for (r = 0; r < 16; r = r + 1) begin
                for (c = 0; c < 16; c = c + 1) begin
                    refC[r][c] = 32'sd0;
                    for (k = 0; k < K_dim; k = k + 1) begin
                        if (use_H_W2) refC[r][c] = refC[r][c] + H[r][k] * W2[k][c];
                        else          refC[r][c] = refC[r][c] + A[r][k] * W1[k][c];
                    end
                    if (use_relu && refC[r][c] < 0) refC[r][c] = 32'sd0;
                end
            end

            @(negedge clk);
            clear_acc = 1; en = 0; relu_en = use_relu[0];
            a_vec_flat = 256'd0; b_vec_flat = 256'd0;
            @(posedge clk);
            @(negedge clk);
            clear_acc = 0; en = 1;

            // Stream skewed inputs for K_dim + 30 cycles (16x16 systolic wave propagation)
            for (t = 0; t < K_dim + 30; t = t + 1) begin
                for (r = 0; r < 16; r = r + 1) begin
                    if (t >= r && (t - r) < K_dim)
                        val_a = use_H_W2 ? H[r][t - r] : A[r][t - r];
                    else
                        val_a = 16'sd0;
                    a_vec_flat[r*16 +: 16] = val_a;
                end
                for (c = 0; c < 16; c = c + 1) begin
                    if (t >= c && (t - c) < K_dim)
                        val_b = use_H_W2 ? W2[t - c][c] : W1[t - c][c];
                    else
                        val_b = 16'sd0;
                    b_vec_flat[c*16 +: 16] = val_b;
                end
                @(posedge clk);
                @(negedge clk);
            end
            en = 0;

            errors = 0;
            for (r = 0; r < 16; r = r + 1)
                for (c = 0; c < 16; c = c + 1)
                    if (dut.out[r][c] !== refC[r][c]) errors = errors + 1;
        end
    endtask

    initial begin
        pass_count = 0;
        #4; rst = 0;

        $display("=== NPU SYSTOLIC ARRAY 16x16 (256 PE MAC = 512 OPS/CYCLE !) ===\n");

        // Initialize signed input activations & neural weights
        for (r = 0; r < 16; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                A[r][k] = ((r * 5 + k * 7) % 15) - 7;

        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                W1[k][c] = ((k * 3 + c * 11) % 13) - 6;

        for (r = 0; r < 16; r = r + 1)
            for (c = 0; c < 16; c = c + 1)
                W2[r][c] = ((r * 9 + c * 5) % 11) - 5;

        // BENCHMARK 1: 16x16 x 16x16 Signed GEMM (8,192 ops)
        run_systolic(16, 0, 0);
        opc       = (2.0 * 16 * 16 * 16) / active_cycles;
        gops_fpga = (opc * 350.0) / 1000.0;
        $display("[BENCHMARK 1] GEMM SIGNÉE 16x16 x 16x16 (8 192 ops) :");
        $display("  Vérification = %0d/256 éléments exacts [%s]", 256 - errors, (errors == 0) ? "OK" : "ERR");
        $display("  Temps réel   = %0d cycles (%0d ns @ 350 MHz) | %.1f ops/cycle -> %.2f GOPS\n",
                 active_cycles, (active_cycles * 1000) / 350, opc, gops_fpga);
        if (errors == 0) pass_count = pass_count + 1;

        // BENCHMARK 2: Full 2-Layer Neural Network Inference (Layer 1: 16x64 * 64x16 + ReLU -> Layer 2: 16x16 * 16x16 + ReLU)
        run_systolic(64, 1, 0);
        cyc1 = active_cycles;
        // Pass Layer 1 ReLU outputs into Layer 2 input buffer (clamped to signed 16-bit)
        for (r = 0; r < 16; r = r + 1)
            for (c = 0; c < 16; c = c + 1)
                H[r][c] = dut.out[r][c][15:0];

        if (errors == 0) begin
            run_systolic(16, 1, 1);
            cyc2 = active_cycles;
            total_cyc = cyc1 + cyc2;
            // Layer 1 = 32,768 MAC ops; Layer 2 = 8,192 MAC ops -> 40,960 ops!
            opc       = (40960.0) / total_cyc;
            gops_fpga = (opc * 350.0) / 1000.0;
            tops_asic = (opc * 2.0)   / 1000.0; // @ 2 GHz ASIC -> TeraOPS!
            $display("[BENCHMARK 2] INFÉRENCE RÉSEAU DE NEURONES 2 COUCHES (40 960 ops MAC + 512 ReLU) :");
            $display("  Couche 1 (16x64 -> 16x16 + ReLU) : 256/256 exacts en %0d cycles", cyc1);
            $display("  Couche 2 (16x16 -> 16x16 + ReLU) : %0d/256 exacts en %0d cycles [%s]", 256 - errors, cyc2, (errors == 0) ? "OK" : "ERR");
            $display("  Total 2 couches = %0d cycles (%0d ns @ 350 MHz) | %.1f ops/cycle", total_cyc, (total_cyc * 1000) / 350, opc);
            $display("  Débit soutenu   = %.2f GOPS @ 350 MHz FPGA | %.2f TOPS @ 2 GHz ASIC !", gops_fpga, tops_asic);
            if (errors == 0) pass_count = pass_count + 1;
        end

        $display("\n=== VERDICT NPU SYSTOLIC ARRAY 16x16 : %0d/2 PASS ===", pass_count);
        $finish;
    end
endmodule

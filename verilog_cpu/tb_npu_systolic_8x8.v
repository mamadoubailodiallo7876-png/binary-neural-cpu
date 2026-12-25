`timescale 1ns/1ps
// Testbench for 8x8 Systolic Array NPU (64 MAC PEs = 128 ops/cycle @ 350 MHz)
// Benchmark 1: Exact signed 8x8 x 8x8 Matrix Multiplication (1,024 ops)
// Benchmark 2: Real Neural Network Layer Y = ReLU(X * W) + Back-to-Back Pipelined 8x8x64 GEMM!
module tb_npu_systolic_8x8;
    reg clk = 0;
    reg rst = 1;
    reg clear_acc = 0;
    reg en = 0;
    reg relu_en = 0;
    reg signed [15:0] a0, a1, a2, a3, a4, a5, a6, a7;
    reg signed [15:0] b0, b1, b2, b3, b4, b5, b6, b7;
    wire [31:0] active_cycles;

    always #1.43 clk = ~clk; // 350 MHz

    npu_systolic_8x8 dut (
        .clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en), .relu_en(relu_en),
        .a0(a0), .a1(a1), .a2(a2), .a3(a3), .a4(a4), .a5(a5), .a6(a6), .a7(a7),
        .b0(b0), .b1(b1), .b2(b2), .b3(b3), .b4(b4), .b5(b5), .b6(b6), .b7(b7),
        .active_cycles(active_cycles)
    );

    reg signed [15:0] A [0:7][0:63];
    reg signed [15:0] B [0:63][0:7];
    reg signed [31:0] ref_C [0:7][0:7];

    integer r, c, k, t, errors, pass_count;
    real opc, gops;

    task run_gemm;
        input integer K_dim;
        input integer use_relu;
        begin
            // Compute reference
            for (r = 0; r < 8; r = r + 1) begin
                for (c = 0; c < 8; c = c + 1) begin
                    ref_C[r][c] = 32'sd0;
                    for (k = 0; k < K_dim; k = k + 1)
                        ref_C[r][c] = ref_C[r][c] + A[r][k] * B[k][c];
                    if (use_relu && ref_C[r][c] < 0) ref_C[r][c] = 32'sd0;
                end
            end

            // Clear accumulators
            @(negedge clk);
            clear_acc = 1; en = 0; relu_en = use_relu[0];
            a0=0; a1=0; a2=0; a3=0; a4=0; a5=0; a6=0; a7=0;
            b0=0; b1=0; b2=0; b3=0; b4=0; b5=0; b6=0; b7=0;
            @(posedge clk);
            @(negedge clk);
            clear_acc = 0; en = 1;

            // Stream skewed inputs for K_dim + 14 cycles (systolic wave propagation)
            for (t = 0; t < K_dim + 14; t = t + 1) begin
                a0 = (t >= 0 && t < K_dim)     ? A[0][t]   : 16'sd0;
                a1 = (t >= 1 && t - 1 < K_dim) ? A[1][t-1] : 16'sd0;
                a2 = (t >= 2 && t - 2 < K_dim) ? A[2][t-2] : 16'sd0;
                a3 = (t >= 3 && t - 3 < K_dim) ? A[3][t-3] : 16'sd0;
                a4 = (t >= 4 && t - 4 < K_dim) ? A[4][t-4] : 16'sd0;
                a5 = (t >= 5 && t - 5 < K_dim) ? A[5][t-5] : 16'sd0;
                a6 = (t >= 6 && t - 6 < K_dim) ? A[6][t-6] : 16'sd0;
                a7 = (t >= 7 && t - 7 < K_dim) ? A[7][t-7] : 16'sd0;

                b0 = (t >= 0 && t < K_dim)     ? B[t][0]   : 16'sd0;
                b1 = (t >= 1 && t - 1 < K_dim) ? B[t-1][1] : 16'sd0;
                b2 = (t >= 2 && t - 2 < K_dim) ? B[t-2][2] : 16'sd0;
                b3 = (t >= 3 && t - 3 < K_dim) ? B[t-3][3] : 16'sd0;
                b4 = (t >= 4 && t - 4 < K_dim) ? B[t-4][4] : 16'sd0;
                b5 = (t >= 5 && t - 5 < K_dim) ? B[t-5][5] : 16'sd0;
                b6 = (t >= 6 && t - 6 < K_dim) ? B[t-6][6] : 16'sd0;
                b7 = (t >= 7 && t - 7 < K_dim) ? B[t-7][7] : 16'sd0;
                @(posedge clk);
                @(negedge clk);
            end
            en = 0;

            errors = 0;
            for (r = 0; r < 8; r = r + 1)
                for (c = 0; c < 8; c = c + 1)
                    if (dut.out[r][c] !== ref_C[r][c]) errors = errors + 1;
        end
    endtask

    initial begin
        pass_count = 0;
        #4; rst = 0;

        $display("=== NPU SYSTOLIC ARRAY 8x8 (64 PE MAC = 128 OPS/CYCLE @ 350 MHz) ===\n");

        // Initialize signed matrices (mix of positive and negative neural weights!)
        for (r = 0; r < 8; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                A[r][k] = ((r * 7 + k * 3) % 19) - 9;

        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 8; c = c + 1)
                B[k][c] = ((k * 5 + c * 11) % 17) - 8;

        // BENCHMARK 1: 8x8 x 8x8 Matrix Multiply (1,024 arithmetic ops)
        run_gemm(8, 0);
        opc  = (2.0 * 8 * 8 * 8) / active_cycles;
        gops = (opc * 350.0) / 1000.0;
        $display("[BENCHMARK 1] GEMM SIGNÉE 8x8 x 8x8 (1 024 ops) :");
        $display("  Vérification = %0d/64 éléments exacts [%s]", 64 - errors, (errors == 0) ? "OK" : "ERR");
        $display("  Temps réel   = %0d cycles (%0d ns @ 350 MHz) | %.1f ops/cycle -> %.2f GOPS\n",
                 active_cycles, (active_cycles * 1000) / 350, opc, gops);
        if (errors == 0) pass_count = pass_count + 1;

        // BENCHMARK 2: Deep Neural Layer Y = ReLU(X[8x64] * W[64x8]) -> 8,192 arithmetic ops + 64 ReLUs!
        run_gemm(64, 1);
        opc  = (2.0 * 8 * 8 * 64) / active_cycles;
        gops = (opc * 350.0) / 1000.0;
        $display("[BENCHMARK 2] COUCHE NEURONALE Y = ReLU(X[8x64] * W[64x8]) (8 192 ops MAC + 64 ReLU) :");
        $display("  Vérification = %0d/64 neurones exacts [%s]", 64 - errors, (errors == 0) ? "OK" : "ERR");
        $display("  Temps réel   = %0d cycles (%0d ns @ 350 MHz) | %.1f ops/cycle -> %.2f milliards d'ops/s (%.2f GOPS !)",
                 active_cycles, (active_cycles * 1000) / 350, opc, gops, gops);
        if (errors == 0) pass_count = pass_count + 1;

        $display("\n=== VERDICT NPU SYSTOLIC ARRAY 8x8 : %0d/2 PASS ===", pass_count);
        $finish;
    end
endmodule

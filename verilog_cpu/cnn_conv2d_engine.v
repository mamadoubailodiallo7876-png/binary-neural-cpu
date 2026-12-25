// Synthesizable 2D Convolutional Neural Network (CNN) Hardware Engine in Verilog
// Modules:
//   1. conv3x3_pe       : 9-MAC parallel INT8 3x3 spatial convolution + ReLU + INT32->INT8 Re-Quantizer (1 cycle)
//   2. maxpool2x2_unit  : Combinational 2x2 INT8 Max-Pooling unit
//   3. cnn_conv2d_accel : Complete 4-Filter Parallel 2D CNN (Conv3x3x4 -> ReLU -> MaxPool2x2 -> FC 36->10 -> Argmax)

module conv3x3_pe (
    input  wire        clk,
    input  wire        rst,
    input  wire        en,
    input  wire [71:0] win_flat,   // 9 x signed 8-bit 3x3 input patch
    input  wire [71:0] ker_flat,   // 9 x signed 8-bit 3x3 filter weights
    output reg  signed [7:0] out_q // ReLU + (acc >>> 7) clamped to [0, 127]
);
    wire signed [7:0] w0 = win_flat[ 7: 0], k0 = ker_flat[ 7: 0];
    wire signed [7:0] w1 = win_flat[15: 8], k1 = ker_flat[15: 8];
    wire signed [7:0] w2 = win_flat[23:16], k2 = ker_flat[23:16];
    wire signed [7:0] w3 = win_flat[31:24], k3 = ker_flat[31:24];
    wire signed [7:0] w4 = win_flat[39:32], k4 = ker_flat[39:32];
    wire signed [7:0] w5 = win_flat[47:40], k5 = ker_flat[47:40];
    wire signed [7:0] w6 = win_flat[55:48], k6 = ker_flat[55:48];
    wire signed [7:0] w7 = win_flat[63:56], k7 = ker_flat[63:56];
    wire signed [7:0] w8 = win_flat[71:64], k8 = ker_flat[71:64];

    // 9 parallel INT8 x INT8 -> INT32 products + adder tree
    wire signed [31:0] acc = (w0 * k0) + (w1 * k1) + (w2 * k2)
                           + (w3 * k3) + (w4 * k4) + (w5 * k5)
                           + (w6 * k6) + (w7 * k7) + (w8 * k8);

    wire signed [31:0] relu_v  = acc[31] ? 32'sd0 : acc;
    wire signed [31:0] shifted = relu_v >>> 7;
    wire signed [7:0]  clamped = (shifted > 32'sd127) ? 8'sd127 : shifted[7:0];

    always @(posedge clk or posedge rst) begin
        if (rst)     out_q <= 8'sd0;
        else if (en) out_q <= clamped;
    end
endmodule


module maxpool2x2_unit (
    input  wire signed [7:0] p00,
    input  wire signed [7:0] p01,
    input  wire signed [7:0] p10,
    input  wire signed [7:0] p11,
    output wire signed [7:0] max_out
);
    wire signed [7:0] m0 = (p00 >= p01) ? p00 : p01;
    wire signed [7:0] m1 = (p10 >= p11) ? p10 : p11;
    assign max_out = (m0 >= m1) ? m0 : m1;
endmodule


module cnn_conv2d_accel (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    output reg         busy,
    output reg         done,
    output reg  [3:0]  pred_class,
    output reg  signed [31:0] pred_score,
    output reg  [31:0] total_cycles
);
    // On-chip SRAMs loaded before asserting `start`
    reg signed [7:0] img_sram [0:63];          // 8x8 INT8 input image (row-major)
    reg signed [7:0] ker_sram [0:3][0:8];      // 4 filters x 3x3 INT8 kernels
    reg signed [7:0] fc_sram  [0:35][0:9];     // 36 -> 10 INT8 FC weights

    // Internal feature map buffers
    reg signed [7:0] fmap   [0:3][0:35];       // 4 x 6x6 post-Conv+ReLU (row-major)
    reg signed [7:0] pooled [0:35];            // 4 x 3x3 flattened post-MaxPool2x2
    reg signed [31:0] fc_acc [0:9];            // 10-class FC accumulators

    // FSM states
    localparam S_IDLE = 3'd0;
    localparam S_CONV = 3'd1;
    localparam S_POOL = 3'd2;
    localparam S_FC   = 3'd3;
    localparam S_ARG  = 3'd4;

    reg [2:0] state;
    reg [5:0] step;
    reg [2:0] conv_r, conv_c;
    reg [5:0] conv_idx_d;
    reg       conv_valid_d;
    reg [1:0] pool_r, pool_c;

    // Build 3x3 window vector for current (conv_r, conv_c)
    wire [5:0] base0 = {conv_r, 3'd0} + {3'd0, conv_c};
    wire [5:0] base1 = base0 + 6'd8;
    wire [5:0] base2 = base0 + 6'd16;
    wire [71:0] win_flat = {
        img_sram[base2 + 6'd2], img_sram[base2 + 6'd1], img_sram[base2],
        img_sram[base1 + 6'd2], img_sram[base1 + 6'd1], img_sram[base1],
        img_sram[base0 + 6'd2], img_sram[base0 + 6'd1], img_sram[base0]
    };

    wire [71:0] ker_flat [0:3];
    wire signed [7:0] conv_out [0:3];

    genvar f;
    generate
        for (f = 0; f < 4; f = f + 1) begin : FILTERS
            assign ker_flat[f] = {
                ker_sram[f][8], ker_sram[f][7], ker_sram[f][6],
                ker_sram[f][5], ker_sram[f][4], ker_sram[f][3],
                ker_sram[f][2], ker_sram[f][1], ker_sram[f][0]
            };
            conv3x3_pe u_conv (
                .clk(clk), .rst(rst), .en(state == S_CONV && step < 6'd36),
                .win_flat(win_flat), .ker_flat(ker_flat[f]),
                .out_q(conv_out[f])
            );
        end
    endgenerate

    // 4 parallel 2x2 MaxPool units (one per filter channel)
    wire [5:0] pbase0 = ({4'd0, pool_r} * 6'd12) + ({4'd0, pool_c} * 6'd2);
    wire [5:0] pbase1 = pbase0 + 6'd6;
    wire signed [7:0] pool_out [0:3];

    generate
        for (f = 0; f < 4; f = f + 1) begin : POOLS
            maxpool2x2_unit u_pool (
                .p00(fmap[f][pbase0]),
                .p01(fmap[f][pbase0 + 6'd1]),
                .p10(fmap[f][pbase1]),
                .p11(fmap[f][pbase1 + 6'd1]),
                .max_out(pool_out[f])
            );
        end
    endgenerate

    integer cls;
    reg [3:0] best_c;
    reg signed [31:0] best_v;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE; step <= 6'd0;
            conv_r <= 3'd0; conv_c <= 3'd0;
            pool_r <= 2'd0; pool_c <= 2'd0;
            busy <= 1'b0; done <= 1'b0;
            pred_class <= 4'd0; pred_score <= 32'sd0;
            total_cycles <= 32'd0;
            conv_valid_d <= 1'b0; conv_idx_d <= 6'd0;
            for (cls = 0; cls < 10; cls = cls + 1) fc_acc[cls] <= 32'sd0;
        end else begin
            done <= 1'b0;

            // Capture registered conv3x3_pe outputs into fmap[0..3]
            if (conv_valid_d) begin
                fmap[0][conv_idx_d] <= conv_out[0];
                fmap[1][conv_idx_d] <= conv_out[1];
                fmap[2][conv_idx_d] <= conv_out[2];
                fmap[3][conv_idx_d] <= conv_out[3];
            end
            conv_valid_d <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        state        <= S_CONV;
                        step         <= 6'd0;
                        conv_r       <= 3'd0;
                        conv_c       <= 3'd0;
                        pool_r       <= 2'd0;
                        pool_c       <= 2'd0;
                        busy         <= 1'b1;
                        total_cycles <= 32'd0;
                        for (cls = 0; cls < 10; cls = cls + 1) fc_acc[cls] <= 32'sd0;
                    end
                end

                S_CONV: begin
                    total_cycles <= total_cycles + 32'd1;
                    if (step < 6'd36) begin
                        conv_valid_d <= 1'b1;
                        conv_idx_d   <= step;
                        step         <= step + 6'd1;
                        if (conv_c == 3'd5) begin
                            conv_c <= 3'd0;
                            conv_r <= conv_r + 3'd1;
                        end else begin
                            conv_c <= conv_c + 3'd1;
                        end
                    end else begin
                        state  <= S_POOL;
                        step   <= 6'd0;
                        pool_r <= 2'd0;
                        pool_c <= 2'd0;
                    end
                end

                S_POOL: begin
                    total_cycles <= total_cycles + 32'd1;
                    pooled[0 * 9 + step] <= pool_out[0];
                    pooled[1 * 9 + step] <= pool_out[1];
                    pooled[2 * 9 + step] <= pool_out[2];
                    pooled[3 * 9 + step] <= pool_out[3];
                    if (step == 6'd8) begin
                        state <= S_FC;
                        step  <= 6'd0;
                    end else begin
                        step <= step + 6'd1;
                        if (pool_c == 2'd2) begin
                            pool_c <= 2'd0;
                            pool_r <= pool_r + 2'd1;
                        end else begin
                            pool_c <= pool_c + 2'd1;
                        end
                    end
                end

                S_FC: begin
                    total_cycles <= total_cycles + 32'd1;
                    // 10 parallel MACs per cycle for FC (36 -> 10)
                    for (cls = 0; cls < 10; cls = cls + 1) begin
                        fc_acc[cls] <= fc_acc[cls] + (pooled[step] * fc_sram[step][cls]);
                    end
                    if (step == 6'd35) begin
                        state <= S_ARG;
                    end else begin
                        step <= step + 6'd1;
                    end
                end

                S_ARG: begin
                    total_cycles <= total_cycles + 32'd1;
                    best_c = 4'd0;
                    best_v = fc_acc[0];
                    for (cls = 1; cls < 10; cls = cls + 1) begin
                        if (fc_acc[cls] > best_v) begin
                            best_v = fc_acc[cls];
                            best_c = cls[3:0];
                        end
                    end
                    pred_class <= best_c;
                    pred_score <= best_v;
                    busy       <= 1'b0;
                    done       <= 1'b1;
                    state      <= S_IDLE;
                end
            endcase
        end
    end
endmodule

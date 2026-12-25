// Synthesizable Hardware Transformer Self-Attention Engine (T=8 tokens, D=8 head dim, INT8)
// Implements Scaled Dot-Product Attention: O = Softmax(Q * K^T / scale) * V
// Modules:
//   1. dot8_pe               : 8-MAC parallel INT8 dot-product unit (1 cycle)
//   2. exp_lut_unit          : Hardware exp(-idx/4) LUT for float-free Softmax
//   3. transformer_attn_accel: Complete 8-Head-Parallel Self-Attention Accelerator (64 MACs/cycle)

module dot8_pe (
    input  wire        clk,
    input  wire        rst,
    input  wire        en,
    input  wire [63:0] a_flat,  // 8 x signed 8-bit
    input  wire [63:0] b_flat,  // 8 x signed 8-bit
    output reg  signed [31:0] dot_out
);
    wire signed [7:0] a0 = a_flat[ 7: 0], b0 = b_flat[ 7: 0];
    wire signed [7:0] a1 = a_flat[15: 8], b1 = b_flat[15: 8];
    wire signed [7:0] a2 = a_flat[23:16], b2 = b_flat[23:16];
    wire signed [7:0] a3 = a_flat[31:24], b3 = b_flat[31:24];
    wire signed [7:0] a4 = a_flat[39:32], b4 = b_flat[39:32];
    wire signed [7:0] a5 = a_flat[47:40], b5 = b_flat[47:40];
    wire signed [7:0] a6 = a_flat[55:48], b6 = b_flat[55:48];
    wire signed [7:0] a7 = a_flat[63:56], b7 = b_flat[63:56];

    wire signed [31:0] sum = (a0 * b0) + (a1 * b1) + (a2 * b2) + (a3 * b3)
                           + (a4 * b4) + (a5 * b5) + (a6 * b6) + (a7 * b7);

    always @(posedge clk or posedge rst) begin
        if (rst)     dot_out <= 32'sd0;
        else if (en) dot_out <= sum;
    end
endmodule


module exp_lut_unit (
    input  wire [3:0] idx,     // Quantized (max - score) >>> 5, clamped 0..15
    output reg  [7:0] exp_val  // round(255 * exp(-idx / 4.0))
);
    always @(*) begin
        case (idx)
            4'd0:  exp_val = 8'd255;
            4'd1:  exp_val = 8'd199;
            4'd2:  exp_val = 8'd155;
            4'd3:  exp_val = 8'd120;
            4'd4:  exp_val = 8'd94;
            4'd5:  exp_val = 8'd73;
            4'd6:  exp_val = 8'd57;
            4'd7:  exp_val = 8'd44;
            4'd8:  exp_val = 8'd35;
            4'd9:  exp_val = 8'd27;
            4'd10: exp_val = 8'd21;
            4'd11: exp_val = 8'd16;
            4'd12: exp_val = 8'd13;
            4'd13: exp_val = 8'd10;
            4'd14: exp_val = 8'd8;
            default: exp_val = 8'd6;
        endcase
    end
endmodule


module transformer_attn_accel (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    output reg         busy,
    output reg         done,
    output reg  [31:0] total_cycles
);
    // On-chip 1D SRAMs: 8 tokens x 8 dims = 64 INT8 elements each
    reg signed [7:0]  q_sram   [0:63];
    reg signed [7:0]  k_sram   [0:63];
    reg signed [7:0]  v_sram   [0:63];
    reg signed [7:0]  out_sram [0:63];

    // Intermediate attention score & Q0.8 probability matrices (8x8)
    reg signed [31:0] scores   [0:63];
    reg        [7:0]  attn_q8  [0:63];

    localparam S_IDLE    = 3'd0;
    localparam S_QK      = 3'd1;
    localparam S_SOFTMAX = 3'd2;
    localparam S_AV      = 3'd3;

    reg [2:0] state;
    reg [3:0] step;
    reg [2:0] qk_row_d;
    reg       qk_valid_d;

    // 8 parallel dot8_pe units (64 MACs/cycle!) compute full row of Q[step] * K[0..7]^T in 1 cycle
    wire [5:0] q_base = {step[2:0], 3'd0};
    wire [63:0] q_vec = {
        q_sram[q_base + 6'd7], q_sram[q_base + 6'd6], q_sram[q_base + 6'd5], q_sram[q_base + 6'd4],
        q_sram[q_base + 6'd3], q_sram[q_base + 6'd2], q_sram[q_base + 6'd1], q_sram[q_base]
    };

    wire [63:0] k_vec [0:7];
    wire signed [31:0] dot_res [0:7];

    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : QK_DOTS
            assign k_vec[j] = {
                k_sram[j*8 + 7], k_sram[j*8 + 6], k_sram[j*8 + 5], k_sram[j*8 + 4],
                k_sram[j*8 + 3], k_sram[j*8 + 2], k_sram[j*8 + 1], k_sram[j*8 + 0]
            };
            dot8_pe u_dot (
                .clk(clk), .rst(rst), .en(state == S_QK && step < 4'd8),
                .a_flat(q_vec), .b_flat(k_vec[j]),
                .dot_out(dot_res[j])
            );
        end
    endgenerate

    // Hardware Softmax Row Max + 8 Parallel Exp LUTs
    wire [5:0] sm_base = {step[2:0], 3'd0};
    reg signed [31:0] row_max;
    reg [3:0] exp_idx [0:7];
    wire [7:0] exp_w  [0:7];
    integer sj;
    reg signed [31:0] diff_tmp;
    always @(*) begin
        row_max = scores[sm_base];
        for (sj = 1; sj < 8; sj = sj + 1) begin
            if (scores[sm_base + sj] > row_max)
                row_max = scores[sm_base + sj];
        end
        for (sj = 0; sj < 8; sj = sj + 1) begin
            diff_tmp = (row_max - scores[sm_base + sj]) >>> 5;
            if (diff_tmp > 32'sd15) exp_idx[sj] = 4'd15;
            else if (diff_tmp < 0)  exp_idx[sj] = 4'd0;
            else                    exp_idx[sj] = diff_tmp[3:0];
        end
    end

    generate
        for (j = 0; j < 8; j = j + 1) begin : SM_EXP
            exp_lut_unit u_exp (.idx(exp_idx[j]), .exp_val(exp_w[j]));
        end
    endgenerate

    wire [15:0] sum_w = exp_w[0] + exp_w[1] + exp_w[2] + exp_w[3]
                      + exp_w[4] + exp_w[5] + exp_w[6] + exp_w[7];

    integer d, k;
    reg signed [31:0] av_acc, av_q;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE; step <= 4'd0;
            busy <= 1'b0; done <= 1'b0;
            total_cycles <= 32'd0;
            qk_valid_d <= 1'b0; qk_row_d <= 3'd0;
        end else begin
            done <= 1'b0;

            if (qk_valid_d) begin
                for (k = 0; k < 8; k = k + 1)
                    scores[{qk_row_d, 3'd0} + k] <= dot_res[k];
            end
            qk_valid_d <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        state        <= S_QK;
                        step         <= 4'd0;
                        busy         <= 1'b1;
                        total_cycles <= 32'd0;
                    end
                end

                // Stage 1: Q * K^T (8 rows x 8 parallel dot8_pe = 64 MACs/cycle -> 9 cycles incl. drain)
                S_QK: begin
                    total_cycles <= total_cycles + 32'd1;
                    if (step < 4'd8) begin
                        qk_valid_d <= 1'b1;
                        qk_row_d   <= step[2:0];
                        step       <= step + 4'd1;
                    end else begin
                        state <= S_SOFTMAX;
                        step  <= 4'd0;
                    end
                end

                // Stage 2: Hardware Softmax via 8 parallel Exp LUTs + normalization (8 cycles)
                S_SOFTMAX: begin
                    total_cycles <= total_cycles + 32'd1;
                    for (k = 0; k < 8; k = k + 1) begin
                        attn_q8[sm_base + k] <= (exp_w[k] * 16'd255) / sum_w;
                    end
                    if (step == 4'd7) begin
                        state <= S_AV;
                        step  <= 4'd0;
                    end else begin
                        step <= step + 4'd1;
                    end
                end

                // Stage 3: Context O = Attn * V (8 parallel output dims per token -> 8 cycles)
                S_AV: begin
                    total_cycles <= total_cycles + 32'd1;
                    for (d = 0; d < 8; d = d + 1) begin
                        av_acc = 32'sd0;
                        for (k = 0; k < 8; k = k + 1) begin
                            av_acc = av_acc + ($signed({1'b0, attn_q8[{step[2:0], 3'd0} + k]}) * v_sram[k * 8 + d]);
                        end
                        av_q = av_acc >>> 8;
                        if (av_q > 32'sd127)       out_sram[{step[2:0], 3'd0} + d] <= 8'sd127;
                        else if (av_q < -32'sd127) out_sram[{step[2:0], 3'd0} + d] <= -8'sd127;
                        else                       out_sram[{step[2:0], 3'd0} + d] <= av_q[7:0];
                    end
                    if (step == 4'd7) begin
                        busy  <= 1'b0;
                        done  <= 1'b1;
                        state <= S_IDLE;
                    end else begin
                        step <= step + 4'd1;
                    end
                end
            endcase
        end
    end
endmodule

// Synthesizable Hardware Mini-LLM / Autoregressive Causal Transformer Chip in Verilog!
// Complete Transformer Decoder Block on Silicon (Vocab=16, Context=8, d_model=8, d_ff=16, INT8):
//   1. Token + Positional Embedding (E_tok + E_pos)
//   2. Linear Q, K, V Projections (>> 6)
//   3. Causal Self-Attention (Q[last]*K^T -> Hardware Exp LUT Softmax -> *V) + Residual 1
//   4. Feed-Forward Network (8 -> 16 ReLU -> 8) + Residual 2
//   5. LM Head (8 -> 16) + Hardware Greedy Argmax + ASCII Decoder!

module mini_llm_chip (
    input  wire       clk,
    input  wire       rst,
    input  wire       start,
    input  wire       kv_cache_en,  // 1 = O(1) Hardware KV-Cache decode, 0 = full recompute
    input  wire       clear_cache,  // Pulse to flush KV-Cache for a new prompt
    input  wire [3:0] seq_len,      // Current prompt length (1..8)
    output reg        busy,
    output reg        done,
    output reg  [3:0] next_token,   // Predicted next token ID (0..15)
    output reg  [7:0] next_ascii,   // Decoded ASCII character
    output reg  [31:0] token_cycles,// Cycles taken to generate this token
    output reg  [31:0] kv_cache_hits // Total token projections skipped via Hardware KV-Cache
);
    // On-chip INT8 Model Weight SRAMs (768 bytes total!)
    reg signed [7:0] E_tok [0:127]; // 16 x 8
    reg signed [7:0] E_pos [0:63];  // 8 x 8
    reg signed [7:0] W_q   [0:63];  // 8 x 8
    reg signed [7:0] W_k   [0:63];  // 8 x 8
    reg signed [7:0] W_v   [0:63];  // 8 x 8
    reg signed [7:0] W_ff1 [0:127]; // 8 x 16
    reg signed [7:0] W_ff2 [0:127]; // 16 x 8
    reg signed [7:0] W_lm  [0:127]; // 8 x 16

    // Input token sequence buffer (up to 8 tokens)
    reg [3:0] tok_buf [0:7];

    // Internal activation buffers
    reg signed [7:0]  X_buf [0:63]; // 8 x 8
    reg signed [7:0]  Q_buf [0:63]; // 8 x 8
    reg signed [7:0]  K_buf [0:63]; // 8 x 8
    reg signed [7:0]  V_buf [0:63]; // 8 x 8
    reg signed [31:0] scores [0:7];
    reg signed [7:0]  h1_vec [0:7];
    reg signed [7:0]  ff_h   [0:15];
    reg signed [7:0]  h2_vec [0:7];

    function signed [7:0] clamp8;
        input signed [31:0] v;
        begin
            if (v > 32'sd127)       clamp8 = 8'sd127;
            else if (v < -32'sd127) clamp8 = -8'sd127;
            else                    clamp8 = v[7:0];
        end
    endfunction

    function [7:0] tok_to_ascii;
        input [3:0] t;
        begin
            // VOCAB = " ABCILMNOPRSUY!\n"
            case (t)
                4'd0:  tok_to_ascii = 8'h20; // ' '
                4'd1:  tok_to_ascii = "A";
                4'd2:  tok_to_ascii = "B";
                4'd3:  tok_to_ascii = "C";
                4'd4:  tok_to_ascii = "I";
                4'd5:  tok_to_ascii = "L";
                4'd6:  tok_to_ascii = "M";
                4'd7:  tok_to_ascii = "N";
                4'd8:  tok_to_ascii = "O";
                4'd9:  tok_to_ascii = "P";
                4'd10: tok_to_ascii = "R";
                4'd11: tok_to_ascii = "S";
                4'd12: tok_to_ascii = "U";
                4'd13: tok_to_ascii = "Y";
                4'd14: tok_to_ascii = "!";
                default: tok_to_ascii = 8'h0A; // '\n'
            endcase
        end
    endfunction

    // 8 Parallel Hardware Exp LUT units for Causal Softmax
    reg  [3:0] exp_idx [0:7];
    wire [7:0] exp_w   [0:7];
    genvar gj;
    generate
        for (gj = 0; gj < 8; gj = gj + 1) begin : LLM_EXP
            exp_lut_unit u_exp (.idx(exp_idx[gj]), .exp_val(exp_w[gj]));
        end
    endgenerate

    // Combinational Causal Softmax Exp Index computation (masked strictly to j < seq_len)
    reg signed [31:0] sc_max, sc_diff;
    integer sj;
    always @(*) begin
        sc_max = scores[0];
        for (sj = 1; sj < 8; sj = sj + 1) begin
            if (sj < seq_len && scores[sj] > sc_max)
                sc_max = scores[sj];
        end
        for (sj = 0; sj < 8; sj = sj + 1) begin
            if (sj < seq_len) begin
                sc_diff = (sc_max - scores[sj]) >>> 5;
                if (sc_diff > 32'sd15) exp_idx[sj] = 4'd15;
                else if (sc_diff < 0)  exp_idx[sj] = 4'd0;
                else                   exp_idx[sj] = sc_diff[3:0];
            end else begin
                exp_idx[sj] = 4'd15;
            end
        end
    end

    localparam S_IDLE    = 3'd0;
    localparam S_EMB_QKV = 3'd1;
    localparam S_ATTN_QK = 3'd2;
    localparam S_ATTN_AV = 3'd3;
    localparam S_FFN1    = 3'd4;
    localparam S_FFN2    = 3'd5;
    localparam S_LM_HEAD = 3'd6;

    reg [2:0] state;
    reg [3:0] step;
    reg [3:0] cached_len; // Number of prefix tokens already stored in K_buf/V_buf

    integer d, k, j, v_id;
    reg signed [31:0] acc_q, acc_k, acc_v, acc_s, acc_a, acc_f, best_logit;
    reg signed [7:0]  x_tmp [0:7];
    reg [15:0] sum_w;
    reg [7:0]  attn_w [0:7];
    reg [3:0]  best_tok;
    reg [2:0]  last_pos;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE; step <= 4'd0; cached_len <= 4'd0;
            busy <= 1'b0; done <= 1'b0;
            next_token <= 4'd0; next_ascii <= 8'd0;
            token_cycles <= 32'd0; kv_cache_hits <= 32'd0;
        end else begin
            done <= 1'b0;
            if (clear_cache) cached_len <= 4'd0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        state        <= S_EMB_QKV;
                        busy         <= 1'b1;
                        token_cycles <= 32'd0;
                        if (kv_cache_en && cached_len > 4'd0 && cached_len < seq_len) begin
                            // Hardware KV-Cache HIT: jump directly to uncached tokens!
                            step          <= cached_len;
                            kv_cache_hits <= kv_cache_hits + {28'd0, cached_len};
                        end else begin
                            step <= 4'd0;
                        end
                    end
                end

                // Stage 1: Token + Pos Embedding & Parallel Q/K/V Projections
                // Without KV-Cache: seq_len cycles | With KV-Cache decode: 1 cycle O(1)!
                S_EMB_QKV: begin
                    token_cycles <= token_cycles + 32'd1;
                    for (d = 0; d < 8; d = d + 1) begin
                        x_tmp[d] = clamp8(E_tok[tok_buf[step[2:0]] * 8 + d] + E_pos[step[2:0] * 8 + d]);
                        X_buf[step[2:0] * 8 + d] <= x_tmp[d];
                    end
                    for (d = 0; d < 8; d = d + 1) begin
                        acc_q = 32'sd0; acc_k = 32'sd0; acc_v = 32'sd0;
                        for (k = 0; k < 8; k = k + 1) begin
                            acc_q = acc_q + (x_tmp[k] * W_q[k * 8 + d]);
                            acc_k = acc_k + (x_tmp[k] * W_k[k * 8 + d]);
                            acc_v = acc_v + (x_tmp[k] * W_v[k * 8 + d]);
                        end
                        Q_buf[step[2:0] * 8 + d] <= clamp8(acc_q >>> 6);
                        K_buf[step[2:0] * 8 + d] <= clamp8(acc_k >>> 6);
                        V_buf[step[2:0] * 8 + d] <= clamp8(acc_v >>> 6);
                    end
                    if (step + 4'd1 >= seq_len) begin
                        if (kv_cache_en) cached_len <= seq_len;
                        state <= S_ATTN_QK;
                    end else begin
                        step <= step + 4'd1;
                    end
                end

                // Stage 2: Causal Self-Attention Q[last] * K[0..seq_len-1]^T (1 cycle)
                S_ATTN_QK: begin
                    token_cycles <= token_cycles + 32'd1;
                    last_pos = seq_len[2:0] - 3'd1;
                    for (j = 0; j < 8; j = j + 1) begin
                        acc_s = 32'sd0;
                        if (j < seq_len) begin
                            for (k = 0; k < 8; k = k + 1)
                                acc_s = acc_s + (Q_buf[last_pos * 8 + k] * K_buf[j * 8 + k]);
                        end
                        scores[j] <= acc_s;
                    end
                    state <= S_ATTN_AV;
                end

                // Stage 3: Hardware Softmax LUT + Attn*V + Residual 1 (1 cycle)
                S_ATTN_AV: begin
                    token_cycles <= token_cycles + 32'd1;
                    last_pos = seq_len[2:0] - 3'd1;
                    sum_w = 16'd0;
                    for (j = 0; j < 8; j = j + 1) begin
                        if (j < seq_len) sum_w = sum_w + exp_w[j];
                    end
                    for (j = 0; j < 8; j = j + 1) begin
                        if (j < seq_len) attn_w[j] = (exp_w[j] * 16'd255) / sum_w;
                        else             attn_w[j] = 8'd0;
                    end
                    for (d = 0; d < 8; d = d + 1) begin
                        acc_a = 32'sd0;
                        for (j = 0; j < 8; j = j + 1) begin
                            if (j < seq_len)
                                acc_a = acc_a + ($signed({1'b0, attn_w[j]}) * V_buf[j * 8 + d]);
                        end
                        h1_vec[d] <= clamp8(X_buf[last_pos * 8 + d] + clamp8(acc_a >>> 8));
                    end
                    state <= S_FFN1;
                end

                // Stage 4: FFN Layer 1 (8 -> 16 ReLU, >> 6) (1 cycle)
                S_FFN1: begin
                    token_cycles <= token_cycles + 32'd1;
                    for (d = 0; d < 16; d = d + 1) begin
                        acc_f = 32'sd0;
                        for (k = 0; k < 8; k = k + 1)
                            acc_f = acc_f + (h1_vec[k] * W_ff1[k * 16 + d]);
                        acc_f = acc_f >>> 6;
                        if (acc_f < 32'sd0) ff_h[d] <= 8'sd0;
                        else                ff_h[d] <= clamp8(acc_f);
                    end
                    state <= S_FFN2;
                end

                // Stage 5: FFN Layer 2 (16 -> 8, >> 6) + Residual 2 (1 cycle)
                S_FFN2: begin
                    token_cycles <= token_cycles + 32'd1;
                    for (d = 0; d < 8; d = d + 1) begin
                        acc_f = 32'sd0;
                        for (k = 0; k < 16; k = k + 1)
                            acc_f = acc_f + (ff_h[k] * W_ff2[k * 8 + d]);
                        h2_vec[d] <= clamp8(h1_vec[d] + clamp8(acc_f >>> 6));
                    end
                    state <= S_LM_HEAD;
                end

                // Stage 6: LM Head (8 -> 16) + Hardware Argmax + ASCII Decode (1 cycle)
                S_LM_HEAD: begin
                    token_cycles <= token_cycles + 32'd1;
                    best_tok = 4'd0;
                    for (v_id = 0; v_id < 16; v_id = v_id + 1) begin
                        acc_f = 32'sd0;
                        for (k = 0; k < 8; k = k + 1)
                            acc_f = acc_f + (h2_vec[k] * W_lm[k * 16 + v_id]);
                        if (v_id == 0 || acc_f > best_logit) begin
                            best_logit = acc_f;
                            best_tok   = v_id[3:0];
                        end
                    end
                    next_token <= best_tok;
                    next_ascii <= tok_to_ascii(best_tok);
                    busy       <= 1'b0;
                    done       <= 1'b1;
                    state      <= S_IDLE;
                end
            endcase
        end
    end
endmodule

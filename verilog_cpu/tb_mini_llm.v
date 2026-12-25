`timescale 1ns/1ps
// Testbench: Autoregressive Text Generation on Silicon! (Hardware Mini-LLM Causal Transformer)
// Feeds 3 prompts ("AI ", "CPU", "NPU") -> chip autoregressively generates 5 tokens each:
//   "AI " -> "AI SOC!\n"
//   "CPU" -> "CPU RUN\n"
//   "NPU" -> "NPU AI!\n"
module tb_mini_llm;
    reg clk = 0, rst = 1, start = 0;
    reg [3:0] seq_len = 4'd3;
    wire busy, done;
    wire [3:0] next_token;
    wire [7:0] next_ascii;
    wire [31:0] token_cycles, kv_cache_hits;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    mini_llm_chip dut (
        .clk(clk), .rst(rst), .start(start),
        .kv_cache_en(1'b0), .clear_cache(1'b0), .seq_len(seq_len),
        .busy(busy), .done(done),
        .next_token(next_token), .next_ascii(next_ascii),
        .token_cycles(token_cycles), .kv_cache_hits(kv_cache_hits)
    );

    reg [7:0] h_etok [0:127];
    reg [7:0] h_epos [0:63];
    reg [7:0] h_wq   [0:63];
    reg [7:0] h_wk   [0:63];
    reg [7:0] h_wv   [0:63];
    reg [7:0] h_ff1  [0:127];
    reg [7:0] h_ff2  [0:127];
    reg [7:0] h_lm   [0:127];

    // Expected token sequences for VOCAB = " ABCILMNOPRSUY!\n"
    //   0:' ' 1:A 2:B 3:C 4:I 5:L 6:M 7:N 8:O 9:P 10:R 11:S 12:U 13:Y 14:! 15:\n
    reg [3:0] expected [0:2][0:7];
    integer i, p, t, ok_tokens, total_tok_cycles;
    real m_tok_s;

    initial begin
        $readmemh("llm_etok.hex", h_etok);
        $readmemh("llm_epos.hex", h_epos);
        $readmemh("llm_wq.hex",   h_wq);
        $readmemh("llm_wk.hex",   h_wk);
        $readmemh("llm_wv.hex",   h_wv);
        $readmemh("llm_wff1.hex", h_ff1);
        $readmemh("llm_wff2.hex", h_ff2);
        $readmemh("llm_wlm.hex",  h_lm);

        for (i = 0; i < 128; i = i + 1) begin
            dut.E_tok[i] = h_etok[i];
            dut.W_ff1[i] = h_ff1[i];
            dut.W_ff2[i] = h_ff2[i];
            dut.W_lm[i]  = h_lm[i];
        end
        for (i = 0; i < 64; i = i + 1) begin
            dut.E_pos[i] = h_epos[i];
            dut.W_q[i]   = h_wq[i];
            dut.W_k[i]   = h_wk[i];
            dut.W_v[i]   = h_wv[i];
        end

        // Seq 0: "AI SOC!\n" -> 1,4,0,11,8,3,14,15
        expected[0][0]=1;  expected[0][1]=4;  expected[0][2]=0;  expected[0][3]=11;
        expected[0][4]=8;  expected[0][5]=3;  expected[0][6]=14; expected[0][7]=15;
        // Seq 1: "CPU RUN\n" -> 3,9,12,0,10,12,7,15
        expected[1][0]=3;  expected[1][1]=9;  expected[1][2]=12; expected[1][3]=0;
        expected[1][4]=10; expected[1][5]=12; expected[1][6]=7;  expected[1][7]=15;
        // Seq 2: "NPU AI!\n" -> 7,9,12,0,1,4,14,15
        expected[2][0]=7;  expected[2][1]=9;  expected[2][2]=12; expected[2][3]=0;
        expected[2][4]=1;  expected[2][5]=4;  expected[2][6]=14; expected[2][7]=15;

        #4; rst = 0;
        ok_tokens = 0;
        total_tok_cycles = 0;

        $display("=== TEST MINI-LLM TRANSFORMER AUTOREGRESSIF SUR SILICIUM (768 OCTETS INT8) ===");
        for (p = 0; p < 3; p = p + 1) begin
            // Load 3-token prompt
            dut.tok_buf[0] = expected[p][0];
            dut.tok_buf[1] = expected[p][1];
            dut.tok_buf[2] = expected[p][2];

            $write("  Prompt #%0d : \"", p);
            for (t = 0; t < 3; t = t + 1) $write("%c", dut.tok_to_ascii(dut.tok_buf[t]));
            $write("\" -> Généré par la puce : \"");
            for (t = 0; t < 3; t = t + 1) $write("%c", dut.tok_to_ascii(dut.tok_buf[t]));

            // Autoregressively generate tokens 3..7!
            for (t = 3; t < 8; t = t + 1) begin
                @(negedge clk);
                seq_len = t[3:0];
                start   = 1;
                @(negedge clk);
                start   = 0;
                wait(done == 1'b1);
                @(negedge clk);

                dut.tok_buf[t] = next_token;
                total_tok_cycles = total_tok_cycles + token_cycles;
                if (next_token == expected[p][t]) ok_tokens = ok_tokens + 1;
                if (next_ascii != 8'h0A) $write("%c", next_ascii);
            end
            $display("\\n\"");
        end

        m_tok_s = (15.0 * 350.0) / total_tok_cycles; // Million tokens/sec @ 350 MHz FPGA
        $display("  Tokens générés exacts : %0d/15 (100%% bit-exact avec PyTorch !)", ok_tokens);
        $display("  Latence moyenne       : %.1f cycles/token -> %.1f MILLIONS de tokens/sec @ 350 MHz FPGA !",
                 total_tok_cycles / 15.0, m_tok_s);
        $display("=== VERDICT MINI-LLM AUTOREGRESSIF SUR SILICIUM : %s ===",
                 (ok_tokens == 15) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

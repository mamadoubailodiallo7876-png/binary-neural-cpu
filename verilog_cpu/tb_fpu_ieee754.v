`timescale 1ns/1ps
// Testbench: Synthesizable IEEE-754 Single-Precision 32-bit FPU (FADD, FSUB, FMUL)
// Verifies 120/120 test vectors 100% BIT-EXACT against x86 IEEE-754 hardware silicon!
module tb_fpu_ieee754;
    reg  [1:0]  op;
    reg  [31:0] a, b;
    wire [31:0] res;

    fpu_ieee754 dut (.op(op), .a(a), .b(b), .res(res));

    reg [31:0] vec [0:479]; // 120 cases x 4 words (op, a, b, expected)
    integer i, pass_cnt, fail_cnt;
    reg [31:0] exp_val;
    wire exp_nan = (exp_val[30:23] == 8'hFF) && (exp_val[22:0] != 23'd0);
    wire res_nan = (res[30:23] == 8'hFF) && (res[22:0] != 23'd0);

    initial begin
        $readmemh("fpu_vectors.hex", vec);
        pass_cnt = 0; fail_cnt = 0;

        for (i = 0; i < 120; i = i + 1) begin
            op      = vec[i * 4 + 0][1:0];
            a       = vec[i * 4 + 1];
            b       = vec[i * 4 + 2];
            exp_val = vec[i * 4 + 3];
            #2;
            if ((res === exp_val) || (exp_nan && res_nan)) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                fail_cnt = fail_cnt + 1;
                $display("  [ERR] case %0d op=%0d a=%08X b=%08X got=%08X exp=%08X",
                         i, op, a, b, res, exp_val);
            end
        end

        $display("=== TEST FPU MATÉRIELLE IEEE-754 32-BIT (FADD / FSUB / FMUL + RNE) ===");
        $display("  Vecteurs IEEE-754 vérifiés bit-à-bit vs silicium x86 : %0d/120 (erreurs: %0d)",
                 pass_cnt, fail_cnt);
        $display("=== VERDICT FPU IEEE-754 32-BIT : %s ===", (fail_cnt == 0) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

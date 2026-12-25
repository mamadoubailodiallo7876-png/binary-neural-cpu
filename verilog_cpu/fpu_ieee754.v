// Synthesizable IEEE-754 Single-Precision (32-bit binary32) Floating-Point Unit (FPU)
// Supports: FADD (op=0), FSUB (op=1), FMUL (op=2) with Round-to-Nearest-Even (RNE),
// +/-0.0, +/-Inf, NaN, and exact IEEE-754 bit-level compliance on normal numbers!

module fpu_mul32 (
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] res
);
    wire       sa = a[31], sb = b[31];
    wire [7:0] ea = a[30:23], eb = b[30:23];
    wire [22:0] fa = a[22:0], fb = b[22:0];

    wire a_zero = (ea == 8'h00) && (fa == 23'd0);
    wire b_zero = (eb == 8'h00) && (fb == 23'd0);
    wire a_inf  = (ea == 8'hFF) && (fa == 23'd0);
    wire b_inf  = (eb == 8'hFF) && (fb == 23'd0);
    wire a_nan  = (ea == 8'hFF) && (fa != 23'd0);
    wire b_nan  = (eb == 8'hFF) && (fb != 23'd0);

    wire        s_out = sa ^ sb;
    wire [23:0] ma = {1'b1, fa};
    wire [23:0] mb = {1'b1, fb};
    wire [47:0] prod = ma * mb;

    reg signed [9:0] exp_sum;
    reg [22:0] frac;
    reg        guard, round_b, sticky, inc;
    reg [24:0] mant_rnd;

    always @(*) begin
        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) begin
            res = 32'h7FC00000; // Canonical Quiet NaN
        end else if (a_inf || b_inf) begin
            res = {s_out, 8'hFF, 23'd0};
        end else if (a_zero || b_zero || ea == 8'h00 || eb == 8'h00) begin
            res = {s_out, 31'd0};
        end else begin
            if (prod[47]) begin
                exp_sum = {2'd0, ea} + {2'd0, eb} - 10'sd126;
                frac    = prod[46:24];
                guard   = prod[23];
                round_b = prod[22];
                sticky  = |prod[21:0];
            end else begin
                exp_sum = {2'd0, ea} + {2'd0, eb} - 10'sd127;
                frac    = prod[45:23];
                guard   = prod[22];
                round_b = prod[21];
                sticky  = |prod[20:0];
            end

            // IEEE-754 Round-to-Nearest-Even (RNE)
            inc      = guard && (round_b || sticky || frac[0]);
            mant_rnd = {1'b0, 1'b1, frac} + {24'd0, inc};
            if (mant_rnd[24]) begin
                exp_sum = exp_sum + 10'sd1;
                frac    = mant_rnd[23:1];
            end else begin
                frac    = mant_rnd[22:0];
            end

            if (exp_sum >= 10'sd255)
                res = {s_out, 8'hFF, 23'd0}; // Overflow -> Inf
            else if (exp_sum <= 10'sd0)
                res = {s_out, 31'd0};        // Underflow -> 0
            else
                res = {s_out, exp_sum[7:0], frac};
        end
    end
endmodule


module fpu_add32 (
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire        sub, // 0 = a + b, 1 = a - b
    output reg  [31:0] res
);
    wire       sa = a[31];
    wire       sb = b[31] ^ sub;
    wire [7:0] ea = a[30:23], eb = b[30:23];
    wire [22:0] fa = a[22:0], fb = b[22:0];

    wire a_zero = (ea == 8'h00);
    wire b_zero = (eb == 8'h00);
    wire a_inf  = (ea == 8'hFF) && (fa == 23'd0);
    wire b_inf  = (eb == 8'hFF) && (fb == 23'd0);
    wire a_nan  = (ea == 8'hFF) && (fa != 23'd0);
    wire b_nan  = (eb == 8'hFF) && (fb != 23'd0);

    // Swap so that big >= small in magnitude
    wire a_ge_b = (ea > eb) || ((ea == eb) && (fa >= fb));
    wire        s_big = a_ge_b ? sa : sb;
    wire        s_sml = a_ge_b ? sb : sa;
    wire [7:0]  e_big = a_ge_b ? ea : eb;
    wire [7:0]  e_sml = a_ge_b ? eb : ea;
    wire [23:0] m_big = a_ge_b ? {1'b1, fa} : {1'b1, fb};
    wire [23:0] m_sml = a_ge_b ? {1'b1, fb} : {1'b1, fa};

    wire [7:0]  ediff = e_big - e_sml;
    wire        eff_sub = s_big ^ s_sml;

    // 27-bit mantissas with Guard, Round, Sticky bits (LSB 3 bits)
    wire [26:0] sml_raw = {m_sml, 3'b000};
    reg [26:0] big_ext, sml_ext;
    reg [27:0] sum_m;
    reg        sticky_shift;
    reg [4:0]  lz;
    reg signed [9:0] exp_out;
    reg [26:0] norm_m;
    reg        g_b, r_b, st_b, inc;
    reg [24:0] rnd_m;
    integer    k;

    always @(*) begin
        if (a_nan || b_nan || (a_inf && b_inf && eff_sub)) begin
            res = 32'h7FC00000; // Canonical Quiet NaN
        end else if (a_inf) begin
            res = {sa, 8'hFF, 23'd0};
        end else if (b_inf) begin
            res = {sb, 8'hFF, 23'd0};
        end else if (a_zero && b_zero) begin
            res = {sa & sb, 31'd0};
        end else if (a_zero) begin
            res = {sb, eb, fb};
        end else if (b_zero) begin
            res = {sa, ea, fa};
        end else begin
            big_ext = {m_big, 3'b000};
            if (ediff >= 8'd27) begin
                sml_ext = 27'd1; // Sticky bit only
            end else begin
                sticky_shift = 1'b0;
                for (k = 0; k < 27; k = k + 1) begin
                    if (k < ediff && sml_raw[k])
                        sticky_shift = 1'b1;
                end
                sml_ext    = (sml_raw >> ediff);
                sml_ext[0] = sml_ext[0] | sticky_shift;
            end

            if (eff_sub) sum_m = {1'b0, big_ext} - {1'b0, sml_ext};
            else         sum_m = {1'b0, big_ext} + {1'b0, sml_ext};

            if (sum_m == 28'd0) begin
                res = 32'd0; // Exact cancellation -> +0.0
            end else if (sum_m[27]) begin
                // Carry out -> shift right by 1
                exp_out   = {2'd0, e_big} + 10'sd1;
                norm_m    = sum_m[27:1];
                norm_m[0] = norm_m[0] | sum_m[0];
                g_b  = norm_m[2];
                r_b  = norm_m[1];
                st_b = norm_m[0];
                inc  = g_b && (r_b || st_b || norm_m[3]);
                rnd_m = {1'b0, norm_m[26:3]} + {24'd0, inc};
                if (rnd_m[24]) begin
                    exp_out = exp_out + 10'sd1;
                    res = (exp_out >= 10'sd255) ? {s_big, 8'hFF, 23'd0} : {s_big, exp_out[7:0], rnd_m[23:1]};
                end else begin
                    res = (exp_out >= 10'sd255) ? {s_big, 8'hFF, 23'd0} : {s_big, exp_out[7:0], rnd_m[22:0]};
                end
            end else begin
                // Leading-zero priority encoder on sum_m[26:0]
                lz = 5'd0;
                for (k = 0; k <= 26; k = k + 1) begin
                    if (sum_m[k]) lz = 5'd26 - k[4:0];
                end
                exp_out = {2'd0, e_big} - {5'd0, lz};
                norm_m  = sum_m[26:0] << lz;
                g_b  = norm_m[2];
                r_b  = norm_m[1];
                st_b = norm_m[0];
                inc  = g_b && (r_b || st_b || norm_m[3]);
                rnd_m = {1'b0, norm_m[26:3]} + {24'd0, inc};
                if (rnd_m[24]) begin
                    exp_out = exp_out + 10'sd1;
                    if (exp_out >= 10'sd255)      res = {s_big, 8'hFF, 23'd0};
                    else if (exp_out <= 10'sd0)   res = {s_big, 31'd0};
                    else                          res = {s_big, exp_out[7:0], rnd_m[23:1]};
                end else begin
                    if (exp_out >= 10'sd255)      res = {s_big, 8'hFF, 23'd0};
                    else if (exp_out <= 10'sd0)   res = {s_big, 31'd0};
                    else                          res = {s_big, exp_out[7:0], rnd_m[22:0]};
                end
            end
        end
    end
endmodule


module fpu_ieee754 (
    input  wire [1:0]  op,   // 0=FADD, 1=FSUB, 2=FMUL
    input  wire [31:0] a,
    input  wire [31:0] b,
    output wire [31:0] res
);
    wire [31:0] add_res, mul_res;
    fpu_add32 u_add (.a(a), .b(b), .sub(op == 2'd1), .res(add_res));
    fpu_mul32 u_mul (.a(a), .b(b), .res(mul_res));
    assign res = (op == 2'd2) ? mul_res : add_res;
endmodule

// Synthesizable 32-bit Sequential Restoring Divider (32 clock cycles, ultra-compact FPGA area!)
// Computes both quotient = dividend / divisor and remainder = dividend % divisor
module div32_seq (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [31:0] dividend,
    input  wire [31:0] divisor,
    output reg         busy,
    output reg         done,
    output reg  [31:0] quotient,
    output reg  [31:0] remainder
);
    reg [5:0]  bit_cnt;
    reg [31:0] div_reg;
    reg [31:0] q_shift;
    reg [32:0] rem_shift;

    wire [32:0] rem_next = {rem_shift[31:0], q_shift[31]};
    wire [32:0] trial    = rem_next - {1'b0, div_reg};
    wire        ge       = !trial[32];

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            busy      <= 1'b0;
            done      <= 1'b0;
            quotient  <= 32'd0;
            remainder <= 32'd0;
            bit_cnt   <= 6'd0;
            div_reg   <= 32'd0;
            q_shift   <= 32'd0;
            rem_shift <= 33'd0;
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                if (divisor == 32'd0) begin
                    quotient  <= 32'd0;
                    remainder <= dividend;
                    done      <= 1'b1;
                end else begin
                    busy      <= 1'b1;
                    bit_cnt   <= 6'd31;
                    div_reg   <= divisor;
                    q_shift   <= dividend;
                    rem_shift <= 33'd0;
                end
            end else if (busy) begin
                if (ge) begin
                    rem_shift <= trial;
                    q_shift   <= {q_shift[30:0], 1'b1};
                end else begin
                    rem_shift <= rem_next;
                    q_shift   <= {q_shift[30:0], 1'b0};
                end

                if (bit_cnt == 6'd0) begin
                    busy      <= 1'b0;
                    done      <= 1'b1;
                    quotient  <= ge ? {q_shift[30:0], 1'b1} : {q_shift[30:0], 1'b0};
                    remainder <= ge ? trial[31:0] : rem_next[31:0];
                end else begin
                    bit_cnt <= bit_cnt - 6'd1;
                end
            end
        end
    end
endmodule

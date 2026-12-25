// FPGA-Optimized 32-bit Hardware ALU (no combinational DIV/MOD -> ~30x smaller & higher Fmax!)
module alu32_fast (
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire [2:0]  alu_op,
    output reg  [31:0] result
);
    localparam ALU_ADD = 3'd0;
    localparam ALU_SUB = 3'd1;
    localparam ALU_MUL = 3'd2;
    localparam ALU_AND = 3'd3;
    localparam ALU_OR  = 3'd4;
    localparam ALU_XOR = 3'd5;
    localparam ALU_SHL = 3'd6;
    localparam ALU_SHR = 3'd7;

    always @(*) begin
        case (alu_op)
            ALU_ADD: result = a + b;
            ALU_SUB: result = a - b;
            ALU_MUL: result = a * b;
            ALU_AND: result = a & b;
            ALU_OR:  result = a | b;
            ALU_XOR: result = a ^ b;
            ALU_SHL: result = a << b[4:0];
            ALU_SHR: result = a >> b[4:0];
            default: result = 32'd0;
        endcase
    end
endmodule

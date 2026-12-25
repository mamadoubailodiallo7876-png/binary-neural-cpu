// Synthesizable 32-bit Hardware ALU in Verilog
module alu32 (
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire [3:0]  alu_op,
    output reg  [31:0] result
);
    localparam ALU_ADD = 4'd0;
    localparam ALU_SUB = 4'd1;
    localparam ALU_MUL = 4'd2;
    localparam ALU_DIV = 4'd3;
    localparam ALU_MOD = 4'd4;
    localparam ALU_AND = 4'd5;
    localparam ALU_OR  = 4'd6;
    localparam ALU_XOR = 4'd7;
    localparam ALU_SHL = 4'd8;
    localparam ALU_SHR = 4'd9;

    always @(*) begin
        case (alu_op)
            ALU_ADD: result = a + b;
            ALU_SUB: result = a - b;
            ALU_MUL: result = a * b;
            ALU_DIV: result = (b != 32'd0) ? (a / b) : 32'd0;
            ALU_MOD: result = (b != 32'd0) ? (a % b) : 32'd0;
            ALU_AND: result = a & b;
            ALU_OR:  result = a | b;
            ALU_XOR: result = a ^ b;
            ALU_SHL: result = a << b[4:0];
            ALU_SHR: result = a >> b[4:0];
            default: result = 32'd0;
        endcase
    end
endmodule

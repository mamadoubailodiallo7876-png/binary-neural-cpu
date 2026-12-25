// Synthesizable 128-bit 4-Lane SIMD Vector Unit (4 x 32-bit parallel lanes)
// Supports VADD, VSUB, VMUL, VMAC (4x FMA = 8 ops/cycle!), VXOR, VAND, and VDOT (hardware neuron!)
module simd_unit128 (
    input  wire [127:0] va,
    input  wire [127:0] vb,
    input  wire [127:0] vd_in,   // Accumulator input for VMAC
    input  wire [2:0]   vop,
    output reg  [127:0] vres,
    output wire [31:0]  dot_res  // 4-lane dot product a0*b0 + a1*b1 + a2*b2 + a3*b3
);
    localparam VOP_ADD = 3'd0;
    localparam VOP_SUB = 3'd1;
    localparam VOP_MUL = 3'd2;
    localparam VOP_MAC = 3'd3;  // vd_in + va * vb (8 arithmetic ops per cycle!)
    localparam VOP_XOR = 3'd4;
    localparam VOP_AND = 3'd5;

    wire [31:0] a0 = va[31:0],   a1 = va[63:32],   a2 = va[95:64],   a3 = va[127:96];
    wire [31:0] b0 = vb[31:0],   b1 = vb[63:32],   b2 = vb[95:64],   b3 = vb[127:96];
    wire [31:0] d0 = vd_in[31:0], d1 = vd_in[63:32], d2 = vd_in[95:64], d3 = vd_in[127:96];

    wire [31:0] p0 = a0 * b0;
    wire [31:0] p1 = a1 * b1;
    wire [31:0] p2 = a2 * b2;
    wire [31:0] p3 = a3 * b3;

    assign dot_res = p0 + p1 + p2 + p3;

    always @(*) begin
        case (vop)
            VOP_ADD: vres = {a3 + b3, a2 + b2, a1 + b1, a0 + b0};
            VOP_SUB: vres = {a3 - b3, a2 - b2, a1 - b1, a0 - b0};
            VOP_MUL: vres = {p3, p2, p1, p0};
            VOP_MAC: vres = {d3 + p3, d2 + p2, d1 + p1, d0 + p0};
            VOP_XOR: vres = va ^ vb;
            VOP_AND: vres = va & vb;
            default: vres = 128'd0;
        endcase
    end
endmodule

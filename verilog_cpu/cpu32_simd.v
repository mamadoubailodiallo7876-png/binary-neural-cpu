// Synthesizable 32-bit Scalar + 128-bit 4-Lane SIMD Vector CPU Core & 4-Core Chip (16 vector lanes!)
module cpu32_simd (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] cycle_count,
    output reg  [31:0] scalar_ops,
    output reg  [31:0] vector_ops,   // Counts individual 32-bit arithmetic ops (4 for VADD/VMUL, 8 for VMAC/VDOT!)
    output wire [31:0] out_r0,
    output wire [127:0] out_v0
);
    // Scalar + Vector Opcodes
    localparam OP_HALT   = 5'd0;
    localparam OP_MOVI   = 5'd1;
    localparam OP_ADD    = 5'd3;
    localparam OP_ADDI   = 5'd4;
    localparam OP_CMPI   = 5'd18;
    localparam OP_JMP    = 5'd19;
    localparam OP_JZ     = 5'd20;
    localparam OP_JGT    = 5'd22;

    // 128-bit SIMD Vector Instructions (4 x 32-bit lanes per cycle!)
    localparam OP_VLOAD  = 5'd24; // V[rd[1:0]] <= vmem[R[ra] + imm]
    localparam OP_VSTORE = 5'd25; // vmem[R[rb] + imm] <= V[ra[1:0]]
    localparam OP_VADD   = 5'd26; // V[rd] <= V[ra] + V[rb]          (4 ops)
    localparam OP_VMUL   = 5'd27; // V[rd] <= V[ra] * V[rb]          (4 ops)
    localparam OP_VMAC   = 5'd28; // V[rd] <= V[rd] + V[ra] * V[rb]  (8 ops!)
    localparam OP_VDOT   = 5'd29; // R[rd] <= dot4(V[ra], V[rb])     (7 ops!)
    localparam OP_VZERO  = 5'd30; // V[rd] <= 0
    localparam OP_VSUM   = 5'd31; // R[rd] <= sum of 4 lanes of V[ra]

    reg [31:0]  imem [0:255];
    reg [127:0] vmem [0:127];  // 128-bit wide Vector RAM (4 x 32-bit words per address!)
    reg [31:0]  regs [0:7];
    reg [127:0] vregs [0:3];   // V0, V1, V2, V3 (128-bit SIMD registers)
    reg [7:0]   pc;
    reg         zf, lt, gt;

    assign out_r0 = regs[0];
    assign out_v0 = vregs[0];

    wire [31:0] instr  = imem[pc];
    wire [4:0]  opcode = instr[31:27];
    wire [2:0]  rd     = instr[26:24];
    wire [2:0]  ra     = instr[23:21];
    wire [2:0]  rb     = instr[20:18];
    wire [31:0] imm    = {14'd0, instr[17:0]};

    reg  [2:0]   vop;
    wire [127:0] vres;
    wire [31:0]  dot_res;

    always @(*) begin
        case (opcode)
            OP_VADD: vop = 3'd0;
            OP_VMUL: vop = 3'd2;
            OP_VMAC: vop = 3'd3;
            default: vop = 3'd0;
        endcase
    end

    simd_unit128 u_simd (
        .va      (vregs[ra[1:0]]),
        .vb      (vregs[rb[1:0]]),
        .vd_in   (vregs[rd[1:0]]),
        .vop     (vop),
        .vres    (vres),
        .dot_res (dot_res)
    );

    wire [127:0] va_cur = vregs[ra[1:0]];
    wire [31:0]  vsum_res = va_cur[31:0] + va_cur[63:32] + va_cur[95:64] + va_cur[127:96];

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 8'd0; zf <= 1'b0; lt <= 1'b0; gt <= 1'b0;
            halted <= 1'b0;
            cycle_count <= 32'd0; scalar_ops <= 32'd0; vector_ops <= 32'd0;
            for (i = 0; i < 8; i = i + 1) regs[i]  <= 32'd0;
            for (i = 0; i < 4; i = i + 1) vregs[i] <= 128'd0;
        end else if (!halted) begin
            cycle_count <= cycle_count + 32'd1;
            case (opcode)
                OP_HALT: halted <= 1'b1;
                OP_MOVI: begin regs[rd] <= imm; scalar_ops <= scalar_ops + 32'd1; pc <= pc + 8'd1; end
                OP_ADD:  begin regs[rd] <= regs[ra] + regs[rb]; scalar_ops <= scalar_ops + 32'd1; pc <= pc + 8'd1; end
                OP_ADDI: begin regs[rd] <= regs[ra] + imm; scalar_ops <= scalar_ops + 32'd1; pc <= pc + 8'd1; end
                OP_CMPI: begin
                    zf <= (regs[ra] == imm); lt <= (regs[ra] < imm); gt <= (regs[ra] > imm);
                    scalar_ops <= scalar_ops + 32'd1; pc <= pc + 8'd1;
                end
                OP_JMP:  begin scalar_ops <= scalar_ops + 32'd1; pc <= imm[7:0]; end
                OP_JZ:   begin scalar_ops <= scalar_ops + 32'd1; pc <= zf ? imm[7:0] : (pc + 8'd1); end
                OP_JGT:  begin scalar_ops <= scalar_ops + 32'd1; pc <= gt ? imm[7:0] : (pc + 8'd1); end

                // 128-bit SIMD instructions
                OP_VZERO: begin
                    vregs[rd[1:0]] <= 128'd0;
                    vector_ops <= vector_ops + 32'd4;
                    pc <= pc + 8'd1;
                end
                OP_VLOAD: begin
                    vregs[rd[1:0]] <= vmem[regs[ra][6:0] + imm[6:0]];
                    vector_ops <= vector_ops + 32'd4;
                    pc <= pc + 8'd1;
                end
                OP_VSTORE: begin
                    vmem[regs[rb][6:0] + imm[6:0]] <= vregs[ra[1:0]];
                    vector_ops <= vector_ops + 32'd4;
                    pc <= pc + 8'd1;
                end
                OP_VADD, OP_VMUL: begin
                    vregs[rd[1:0]] <= vres;
                    vector_ops <= vector_ops + 32'd4;
                    pc <= pc + 8'd1;
                end
                OP_VMAC: begin
                    vregs[rd[1:0]] <= vres;
                    vector_ops <= vector_ops + 32'd8; // 4 MUL + 4 ADD in 1 clock cycle!
                    pc <= pc + 8'd1;
                end
                OP_VDOT: begin
                    regs[rd] <= dot_res;
                    vector_ops <= vector_ops + 32'd7; // 4 MUL + 3 ADD in 1 clock cycle!
                    pc <= pc + 8'd1;
                end
                OP_VSUM: begin
                    regs[rd] <= vsum_res;
                    vector_ops <= vector_ops + 32'd3;
                    pc <= pc + 8'd1;
                end
                default: halted <= 1'b1;
            endcase
        end
    end
endmodule

// 4-Core 128-bit SIMD Processor (16 parallel 32-bit lanes = up to 32 ops/cycle!)
module multicore_simd_cpu32 (
    input  wire        clk,
    input  wire        rst,
    output wire [3:0]  core_halted,
    output wire        all_halted,
    output reg  [31:0] wall_cycles,
    output wire [31:0] total_ops,
    output wire [31:0] c0_r0, c1_r0, c2_r0, c3_r0,
    output wire [31:0] reduced_sum_r0
);
    wire [31:0] cyc0, cyc1, cyc2, cyc3;
    wire [31:0] s0, s1, s2, s3;
    wire [31:0] v0, v1, v2, v3;
    wire [127:0] vo0, vo1, vo2, vo3;

    cpu32_simd core0 (.clk(clk), .rst(rst), .halted(core_halted[0]), .cycle_count(cyc0), .scalar_ops(s0), .vector_ops(v0), .out_r0(c0_r0), .out_v0(vo0));
    cpu32_simd core1 (.clk(clk), .rst(rst), .halted(core_halted[1]), .cycle_count(cyc1), .scalar_ops(s1), .vector_ops(v1), .out_r0(c1_r0), .out_v0(vo1));
    cpu32_simd core2 (.clk(clk), .rst(rst), .halted(core_halted[2]), .cycle_count(cyc2), .scalar_ops(s2), .vector_ops(v2), .out_r0(c2_r0), .out_v0(vo2));
    cpu32_simd core3 (.clk(clk), .rst(rst), .halted(core_halted[3]), .cycle_count(cyc3), .scalar_ops(s3), .vector_ops(v3), .out_r0(c3_r0), .out_v0(vo3));

    assign all_halted     = &core_halted;
    assign reduced_sum_r0 = c0_r0 + c1_r0 + c2_r0 + c3_r0;
    assign total_ops      = (s0 + v0) + (s1 + v1) + (s2 + v2) + (s3 + v3);

    always @(posedge clk or posedge rst) begin
        if (rst) wall_cycles <= 32'd0;
        else if (!all_halted) wall_cycles <= wall_cycles + 32'd1;
    end
endmodule

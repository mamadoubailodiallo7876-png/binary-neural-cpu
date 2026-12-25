// Synthesizable Standard RISC-V RV32I 32-bit Processor Core (Official RISC-V ISA Encoding!)
// Implements:
//   - 32 x 32-bit Register File (x0 hardwired to 0)
//   - Full RV32I ALU: ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND (Register & Immediate)
//   - Upper Immediates: LUI, AUIPC
//   - Control Flow: JAL, JALR, BEQ, BNE, BLT, BGE, BLTU, BGEU
//   - Memory: LW, SW + MMIO UART TX at 0x10000000
//   - System: EBREAK (halt)

module riscv_rv32i_alu (
    input  wire [3:0]  alu_op,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    wire signed [31:0] sa = a;
    wire signed [31:0] sb = b;

    always @(*) begin
        case (alu_op)
            4'd0: y = a + b;                        // ADD
            4'd1: y = a - b;                        // SUB
            4'd2: y = a << b[4:0];                  // SLL
            4'd3: y = (sa < sb) ? 32'd1 : 32'd0;    // SLT
            4'd4: y = (a < b)   ? 32'd1 : 32'd0;    // SLTU
            4'd5: y = a ^ b;                        // XOR
            4'd6: y = a >> b[4:0];                  // SRL
            4'd7: y = sa >>> b[4:0];                // SRA
            4'd8: y = a | b;                        // OR
            4'd9: y = a & b;                        // AND
            default: y = 32'd0;
        endcase
    end
endmodule


module riscv_rv32im_mdu (
    input  wire [2:0]  funct3,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    wire signed [31:0] sa = a;
    wire signed [31:0] sb = b;
    wire signed [63:0] prod_ss = sa * sb;
    wire signed [63:0] prod_su = $signed({{32{a[31]}}, a}) * $signed({32'd0, b});
    wire        [63:0] prod_uu = {32'd0, a} * {32'd0, b};

    always @(*) begin
        case (funct3)
            3'b000: y = prod_uu[31:0];   // MUL
            3'b001: y = prod_ss[63:32];  // MULH
            3'b010: y = prod_su[63:32];  // MULHSU
            3'b011: y = prod_uu[63:32];  // MULHU
            3'b100: begin                // DIV (official RISC-V corner cases!)
                if (b == 32'd0)                             y = 32'hFFFF_FFFF;
                else if (a == 32'h8000_0000 && b == 32'hFFFF_FFFF) y = 32'h8000_0000;
                else                                        y = sa / sb;
            end
            3'b101: y = (b == 32'd0) ? 32'hFFFF_FFFF : (a / b); // DIVU
            3'b110: begin                // REM (official RISC-V corner cases!)
                if (b == 32'd0)                             y = a;
                else if (a == 32'h8000_0000 && b == 32'hFFFF_FFFF) y = 32'd0;
                else                                        y = sa % sb;
            end
            3'b111: y = (b == 32'd0) ? a : (a % b);             // REMU
        endcase
    end
endmodule


module riscv_rv32i (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] total_cycles,
    output reg  [31:0] pc,
    output wire [31:0] x10_a0, // ABI return value register a0 (x10)
    output wire [31:0] x11_a1, // ABI register a1 (x11)
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte
);
    // Standard RV32I Opcodes
    localparam OP_LUI    = 7'b0110111;
    localparam OP_AUIPC  = 7'b0010111;
    localparam OP_JAL    = 7'b1101111;
    localparam OP_JALR   = 7'b1100111;
    localparam OP_BRANCH = 7'b1100011;
    localparam OP_LOAD   = 7'b0000011;
    localparam OP_STORE  = 7'b0100011;
    localparam OP_OPIMM  = 7'b0010011;
    localparam OP_OP     = 7'b0110011;
    localparam OP_SYSTEM = 7'b1110011;

    // 4 KB IMEM (1024 words) & 4 KB DMEM (1024 words)
    reg [31:0] imem [0:1023];
    reg [31:0] dmem [0:1023];
    reg [31:0] regs [0:31];

    assign x10_a0 = regs[10];
    assign x11_a1 = regs[11];

    // Fetch & Decode
    wire [31:0] instr  = imem[pc[11:2]];
    wire [6:0]  opcode = instr[6:0];
    wire [4:0]  rd     = instr[11:7];
    wire [2:0]  funct3 = instr[14:12];
    wire [4:0]  rs1    = instr[19:15];
    wire [4:0]  rs2    = instr[24:20];
    wire [6:0]  funct7 = instr[31:25];

    wire [31:0] r1 = (rs1 == 5'd0) ? 32'd0 : regs[rs1];
    wire [31:0] r2 = (rs2 == 5'd0) ? 32'd0 : regs[rs2];

    // Official RV32I Sign-Extended Immediates
    wire [31:0] imm_i = {{20{instr[31]}}, instr[31:20]};
    wire [31:0] imm_s = {{20{instr[31]}}, instr[31:25], instr[11:7]};
    wire [31:0] imm_b = {{19{instr[31]}}, instr[31], instr[7], instr[30:25], instr[11:8], 1'b0};
    wire [31:0] imm_u = {instr[31:12], 12'd0};
    wire [31:0] imm_j = {{11{instr[31]}}, instr[31], instr[19:12], instr[20], instr[30:21], 1'b0};

    // ALU Control
    wire is_m_ext = (opcode == OP_OP) && (funct7 == 7'b0000001);
    reg [3:0] alu_op;
    always @(*) begin
        if (opcode == OP_OP || opcode == OP_OPIMM) begin
            case (funct3)
                3'b000: alu_op = (opcode == OP_OP && funct7[5]) ? 4'd1 : 4'd0; // SUB / ADD
                3'b001: alu_op = 4'd2; // SLL
                3'b010: alu_op = 4'd3; // SLT
                3'b011: alu_op = 4'd4; // SLTU
                3'b100: alu_op = 4'd5; // XOR
                3'b101: alu_op = funct7[5] ? 4'd7 : 4'd6; // SRA / SRL
                3'b110: alu_op = 4'd8; // OR
                3'b111: alu_op = 4'd9; // AND
            endcase
        end else begin
            alu_op = 4'd0; // Address addition for LW/SW
        end
    end

    wire [31:0] alu_b = (opcode == OP_OP) ? r2 :
                        (opcode == OP_STORE) ? imm_s : imm_i;
    wire [31:0] alu_y, mdu_y;
    wire [31:0] exec_y = is_m_ext ? mdu_y : alu_y;

    riscv_rv32i_alu  u_alu (.alu_op(alu_op), .a(r1), .b(alu_b), .y(alu_y));
    riscv_rv32im_mdu u_mdu (.funct3(funct3), .a(r1), .b(r2),    .y(mdu_y));

    // Branch condition
    reg br_taken;
    always @(*) begin
        case (funct3)
            3'b000: br_taken = (r1 == r2);                          // BEQ
            3'b001: br_taken = (r1 != r2);                          // BNE
            3'b100: br_taken = ($signed(r1) <  $signed(r2));        // BLT
            3'b101: br_taken = ($signed(r1) >= $signed(r2));        // BGE
            3'b110: br_taken = (r1 <  r2);                          // BLTU
            3'b111: br_taken = (r1 >= r2);                          // BGEU
            default: br_taken = 1'b0;
        endcase
    end

    wire [31:0] pc_plus4 = pc + 32'd4;

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 32'd0; halted <= 1'b0; total_cycles <= 32'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            for (i = 0; i < 32; i = i + 1) regs[i] <= 32'd0;
        end else if (!halted) begin
            total_cycles  <= total_cycles + 32'd1;
            uart_tx_valid <= 1'b0;

            case (opcode)
                OP_LUI: begin
                    if (rd != 5'd0) regs[rd] <= imm_u;
                    pc <= pc_plus4;
                end
                OP_AUIPC: begin
                    if (rd != 5'd0) regs[rd] <= pc + imm_u;
                    pc <= pc_plus4;
                end
                OP_JAL: begin
                    if (rd != 5'd0) regs[rd] <= pc_plus4;
                    pc <= pc + imm_j;
                end
                OP_JALR: begin
                    if (rd != 5'd0) regs[rd] <= pc_plus4;
                    pc <= (r1 + imm_i) & ~32'd1;
                end
                OP_BRANCH: begin
                    pc <= br_taken ? (pc + imm_b) : pc_plus4;
                end
                OP_LOAD: begin
                    if (rd != 5'd0) regs[rd] <= dmem[alu_y[11:2]];
                    pc <= pc_plus4;
                end
                OP_STORE: begin
                    if (alu_y == 32'h1000_0000) begin
                        uart_tx_valid <= 1'b1;
                        uart_tx_byte  <= r2[7:0];
                    end else begin
                        dmem[alu_y[11:2]] <= r2;
                    end
                    pc <= pc_plus4;
                end
                OP_OPIMM, OP_OP: begin
                    if (rd != 5'd0) regs[rd] <= exec_y;
                    pc <= pc_plus4;
                end
                OP_SYSTEM: begin
                    halted <= 1'b1; // EBREAK / ECALL halts cleanly
                end
                default: pc <= pc_plus4;
            endcase
            regs[0] <= 32'd0; // Enforce x0 == 0 invariant
        end
    end
endmodule

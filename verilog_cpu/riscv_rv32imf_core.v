// Synthesizable Standard RISC-V RV32IMF 32-bit Processor Core (I + M + F IEEE-754 Single-Precision!)
// Unifies:
//   - Official RV32I Integer ISA (32 x 32-bit integer registers x0..x31)
//   - Official M-Extension (MUL/MULH/DIV/DIVU/REM/REMU via riscv_rv32im_mdu)
//   - Official F-Extension (32 x 32-bit IEEE-754 FP32 registers f0..f31 via fpu_ieee754!)
//     Supports: FLW, FSW, FADD.S, FSUB.S, FMUL.S, FMV.X.W, FMV.W.X + MMIO UART (0x10000000)

module riscv_rv32imf_core (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] total_cycles,
    output reg  [31:0] pc,
    output wire [31:0] x10_a0,
    output wire [31:0] f10_fa0, // ABI float return register fa0 (f10)
    output wire [31:0] f11_fa1, // ABI float register fa1 (f11)
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte
);
    localparam OP_LUI      = 7'b0110111;
    localparam OP_AUIPC    = 7'b0010111;
    localparam OP_JAL      = 7'b1101111;
    localparam OP_JALR     = 7'b1100111;
    localparam OP_BRANCH   = 7'b1100011;
    localparam OP_LOAD     = 7'b0000011;
    localparam OP_STORE    = 7'b0100011;
    localparam OP_OPIMM    = 7'b0010011;
    localparam OP_OP       = 7'b0110011;
    localparam OP_LOAD_FP  = 7'b0000111; // FLW
    localparam OP_STORE_FP = 7'b0100111; // FSW
    localparam OP_OP_FP    = 7'b1010011; // FADD.S, FSUB.S, FMUL.S, FMV.X.W, FMV.W.X
    localparam OP_SYSTEM   = 7'b1110011;

    reg [31:0] imem  [0:1023];
    reg [31:0] dmem  [0:1023];
    reg [31:0] regs  [0:31]; // Integer register file x0..x31
    reg [31:0] fregs [0:31]; // IEEE-754 FP32 register file f0..f31

    assign x10_a0  = regs[10];
    assign f10_fa0 = fregs[10];
    assign f11_fa1 = fregs[11];

    wire [31:0] instr  = imem[pc[11:2]];
    wire [6:0]  opcode = instr[6:0];
    wire [4:0]  rd     = instr[11:7];
    wire [2:0]  funct3 = instr[14:12];
    wire [4:0]  rs1    = instr[19:15];
    wire [4:0]  rs2    = instr[24:20];
    wire [6:0]  funct7 = instr[31:25];

    wire [31:0] r1  = (rs1 == 5'd0) ? 32'd0 : regs[rs1];
    wire [31:0] r2  = (rs2 == 5'd0) ? 32'd0 : regs[rs2];
    wire [31:0] fr1 = fregs[rs1];
    wire [31:0] fr2 = fregs[rs2];

    wire [31:0] imm_i = {{20{instr[31]}}, instr[31:20]};
    wire [31:0] imm_s = {{20{instr[31]}}, instr[31:25], instr[11:7]};
    wire [31:0] imm_b = {{19{instr[31]}}, instr[31], instr[7], instr[30:25], instr[11:8], 1'b0};
    wire [31:0] imm_u = {instr[31:12], 12'd0};
    wire [31:0] imm_j = {{11{instr[31]}}, instr[31], instr[19:12], instr[20], instr[30:21], 1'b0};

    // Integer ALU + M-Extension MDU
    wire is_m_ext = (opcode == OP_OP) && (funct7 == 7'b0000001);
    reg [3:0] alu_op;
    always @(*) begin
        if (opcode == OP_OP || opcode == OP_OPIMM) begin
            case (funct3)
                3'b000: alu_op = (opcode == OP_OP && funct7[5]) ? 4'd1 : 4'd0;
                3'b001: alu_op = 4'd2;
                3'b010: alu_op = 4'd3;
                3'b011: alu_op = 4'd4;
                3'b100: alu_op = 4'd5;
                3'b101: alu_op = funct7[5] ? 4'd7 : 4'd6;
                3'b110: alu_op = 4'd8;
                3'b111: alu_op = 4'd9;
            endcase
        end else begin
            alu_op = 4'd0;
        end
    end

    wire [31:0] alu_b = (opcode == OP_OP) ? r2 :
                        (opcode == OP_STORE || opcode == OP_STORE_FP) ? imm_s : imm_i;
    wire [31:0] alu_y, mdu_y;
    wire [31:0] int_exec_y = is_m_ext ? mdu_y : alu_y;

    riscv_rv32i_alu  u_alu (.alu_op(alu_op), .a(r1), .b(alu_b), .y(alu_y));
    riscv_rv32im_mdu u_mdu (.funct3(funct3), .a(r1), .b(r2),    .y(mdu_y));

    // Hardware IEEE-754 Single-Precision FPU (FADD.S, FSUB.S, FMUL.S)
    wire [1:0] fpu_op = (funct7 == 7'b0000100) ? 2'd1 : // FSUB.S
                        (funct7 == 7'b0001000) ? 2'd2 : // FMUL.S
                                                 2'd0;  // FADD.S
    wire [31:0] fpu_y;
    fpu_ieee754 u_fpu (.op(fpu_op), .a(fr1), .b(fr2), .res(fpu_y));

    // Branch comparator
    reg br_taken;
    always @(*) begin
        case (funct3)
            3'b000: br_taken = (r1 == r2);
            3'b001: br_taken = (r1 != r2);
            3'b100: br_taken = ($signed(r1) <  $signed(r2));
            3'b101: br_taken = ($signed(r1) >= $signed(r2));
            3'b110: br_taken = (r1 <  r2);
            3'b111: br_taken = (r1 >= r2);
            default: br_taken = 1'b0;
        endcase
    end

    wire [31:0] pc_plus4 = pc + 32'd4;
    integer i;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 32'd0; halted <= 1'b0; total_cycles <= 32'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            for (i = 0; i < 32; i = i + 1) begin
                regs[i]  <= 32'd0;
                fregs[i] <= 32'd0;
            end
        end else if (!halted) begin
            total_cycles  <= total_cycles + 32'd1;
            uart_tx_valid <= 1'b0;

            case (opcode)
                OP_LUI:    begin if (rd != 5'd0) regs[rd] <= imm_u; pc <= pc_plus4; end
                OP_AUIPC:  begin if (rd != 5'd0) regs[rd] <= pc + imm_u; pc <= pc_plus4; end
                OP_JAL:    begin if (rd != 5'd0) regs[rd] <= pc_plus4; pc <= pc + imm_j; end
                OP_JALR:   begin if (rd != 5'd0) regs[rd] <= pc_plus4; pc <= (r1 + imm_i) & ~32'd1; end
                OP_BRANCH: begin pc <= br_taken ? (pc + imm_b) : pc_plus4; end
                OP_LOAD:   begin if (rd != 5'd0) regs[rd] <= dmem[alu_y[11:2]]; pc <= pc_plus4; end
                OP_STORE: begin
                    if (alu_y == 32'h1000_0000) begin
                        uart_tx_valid <= 1'b1; uart_tx_byte <= r2[7:0];
                    end else begin
                        dmem[alu_y[11:2]] <= r2;
                    end
                    pc <= pc_plus4;
                end
                OP_OPIMM, OP_OP: begin
                    if (rd != 5'd0) regs[rd] <= int_exec_y;
                    pc <= pc_plus4;
                end
                // ---- Official RISC-V F-Extension (IEEE-754 FP32!) ----
                OP_LOAD_FP: begin
                    fregs[rd] <= dmem[alu_y[11:2]];
                    pc <= pc_plus4;
                end
                OP_STORE_FP: begin
                    dmem[alu_y[11:2]] <= fr2;
                    pc <= pc_plus4;
                end
                OP_OP_FP: begin
                    if (funct7 == 7'b1110000) begin
                        // FMV.X.W: move FP32 bits -> integer reg rd
                        if (rd != 5'd0) regs[rd] <= fr1;
                    end else if (funct7 == 7'b1111000) begin
                        // FMV.W.X: move integer reg rs1 -> FP32 reg fd
                        fregs[rd] <= r1;
                    end else begin
                        // FADD.S, FSUB.S, FMUL.S
                        fregs[rd] <= fpu_y;
                    end
                    pc <= pc_plus4;
                end
                OP_SYSTEM: halted <= 1'b1;
                default:   pc <= pc_plus4;
            endcase
            regs[0] <= 32'd0;
        end
    end
endmodule

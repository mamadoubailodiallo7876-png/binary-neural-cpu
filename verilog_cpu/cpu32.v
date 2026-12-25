// Synthesizable 32-bit RISC CPU in Verilog with 8 registers, 256x32 RAM, Stack (PUSH/POP/CALL/RET)
module cpu32 (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] cycle_count,
    output wire [31:0] out_r0,
    output wire [31:0] out_r1
);
    // Opcodes (5-bit: instr[31:27])
    localparam OP_HALT  = 5'd0;
    localparam OP_MOVI  = 5'd1;
    localparam OP_MOV   = 5'd2;
    localparam OP_ADD   = 5'd3;
    localparam OP_ADDI  = 5'd4;
    localparam OP_SUB   = 5'd5;
    localparam OP_SUBI  = 5'd6;
    localparam OP_MUL   = 5'd7;
    localparam OP_DIV   = 5'd8;
    localparam OP_MOD   = 5'd9;
    localparam OP_AND   = 5'd10;
    localparam OP_OR    = 5'd11;
    localparam OP_XOR   = 5'd12;
    localparam OP_SHL   = 5'd13;
    localparam OP_SHR   = 5'd14;
    localparam OP_LOAD  = 5'd15;
    localparam OP_STORE = 5'd16;
    localparam OP_CMP   = 5'd17;
    localparam OP_CMPI  = 5'd18;
    localparam OP_JMP   = 5'd19;
    localparam OP_JZ    = 5'd20;
    localparam OP_JNZ   = 5'd21;
    localparam OP_JGT   = 5'd22;
    localparam OP_JLT   = 5'd23;
    localparam OP_PUSH  = 5'd24;
    localparam OP_POP   = 5'd25;
    localparam OP_CALL  = 5'd26;
    localparam OP_RET   = 5'd27;

    // Hardware memories & register file
    reg [31:0] imem [0:255];   // Instruction ROM
    reg [31:0] dmem [0:255];   // Data RAM (top used as hardware stack)
    reg [31:0] regs [0:7];     // R0 .. R7
    reg [7:0]  pc;
    reg [7:0]  sp;
    reg        zf, lt, gt;

    assign out_r0 = regs[0];
    assign out_r1 = regs[1];

    // Instruction decode
    wire [31:0] instr  = imem[pc];
    wire [4:0]  opcode = instr[31:27];
    wire [2:0]  rd     = instr[26:24];
    wire [2:0]  ra     = instr[23:21];
    wire [2:0]  rb     = instr[20:18];
    wire [31:0] imm    = {14'd0, instr[17:0]};

    // ALU wiring
    reg  [3:0]  alu_op;
    reg  [31:0] alu_b;
    wire [31:0] alu_res;

    always @(*) begin
        alu_op = 4'd0;
        alu_b  = regs[rb];
        case (opcode)
            OP_ADD:  begin alu_op = 4'd0; alu_b = regs[rb]; end
            OP_ADDI: begin alu_op = 4'd0; alu_b = imm;      end
            OP_SUB:  begin alu_op = 4'd1; alu_b = regs[rb]; end
            OP_SUBI: begin alu_op = 4'd1; alu_b = imm;      end
            OP_MUL:  begin alu_op = 4'd2; alu_b = regs[rb]; end
            OP_DIV:  begin alu_op = 4'd3; alu_b = regs[rb]; end
            OP_MOD:  begin alu_op = 4'd4; alu_b = regs[rb]; end
            OP_AND:  begin alu_op = 4'd5; alu_b = regs[rb]; end
            OP_OR:   begin alu_op = 4'd6; alu_b = regs[rb]; end
            OP_XOR:  begin alu_op = 4'd7; alu_b = regs[rb]; end
            OP_SHL:  begin alu_op = 4'd8; alu_b = imm;      end
            OP_SHR:  begin alu_op = 4'd9; alu_b = imm;      end
            default: begin alu_op = 4'd0; alu_b = regs[rb]; end
        endcase
    end

    alu32 u_alu (
        .a      (regs[ra]),
        .b      (alu_b),
        .alu_op (alu_op),
        .result (alu_res)
    );

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc          <= 8'd0;
            sp          <= 8'd255;
            zf          <= 1'b0;
            lt          <= 1'b0;
            gt          <= 1'b0;
            halted      <= 1'b0;
            cycle_count <= 32'd0;
            for (i = 0; i < 8; i = i + 1) regs[i] <= 32'd0;
        end else if (!halted) begin
            cycle_count <= cycle_count + 32'd1;
            case (opcode)
                OP_HALT: begin
                    halted <= 1'b1;
                end
                OP_MOVI: begin
                    regs[rd] <= imm;
                    pc <= pc + 8'd1;
                end
                OP_MOV: begin
                    regs[rd] <= regs[ra];
                    pc <= pc + 8'd1;
                end
                OP_ADD, OP_ADDI, OP_SUB, OP_SUBI, OP_MUL, OP_DIV, OP_MOD,
                OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR: begin
                    regs[rd] <= alu_res;
                    pc <= pc + 8'd1;
                end
                OP_LOAD: begin
                    regs[rd] <= dmem[regs[ra][7:0]];
                    pc <= pc + 8'd1;
                end
                OP_STORE: begin
                    dmem[regs[rb][7:0]] <= regs[ra];
                    pc <= pc + 8'd1;
                end
                OP_CMP: begin
                    zf <= (regs[ra] == regs[rb]);
                    lt <= (regs[ra] <  regs[rb]);
                    gt <= (regs[ra] >  regs[rb]);
                    pc <= pc + 8'd1;
                end
                OP_CMPI: begin
                    zf <= (regs[ra] == imm);
                    lt <= (regs[ra] <  imm);
                    gt <= (regs[ra] >  imm);
                    pc <= pc + 8'd1;
                end
                OP_JMP: begin
                    pc <= imm[7:0];
                end
                OP_JZ: begin
                    pc <= zf ? imm[7:0] : (pc + 8'd1);
                end
                OP_JNZ: begin
                    pc <= (!zf) ? imm[7:0] : (pc + 8'd1);
                end
                OP_JGT: begin
                    pc <= gt ? imm[7:0] : (pc + 8'd1);
                end
                OP_JLT: begin
                    pc <= lt ? imm[7:0] : (pc + 8'd1);
                end
                OP_PUSH: begin
                    dmem[sp] <= regs[ra];
                    sp <= sp - 8'd1;
                    pc <= pc + 8'd1;
                end
                OP_POP: begin
                    regs[rd] <= dmem[sp + 8'd1];
                    sp <= sp + 8'd1;
                    pc <= pc + 8'd1;
                end
                OP_CALL: begin
                    dmem[sp] <= {24'd0, pc + 8'd1};
                    sp <= sp - 8'd1;
                    pc <= imm[7:0];
                end
                OP_RET: begin
                    pc <= dmem[sp + 8'd1][7:0];
                    sp <= sp + 8'd1;
                end
                default: begin
                    halted <= 1'b1;
                end
            endcase
        end
    end
endmodule

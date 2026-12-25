// Synthesizable 5-Stage Pipelined Standard RISC-V RV32IM Processor Core (IF -> ID -> EX -> MEM -> WB)
// Features:
//   - Full EX->EX and MEM->EX Hardware Data Forwarding (zero stalls on back-to-back ALU/MDU ops!)
//   - Hardware Load-Use Hazard Detection & 1-cycle Bubble Insertion
//   - Control-Hazard Pipeline Flush on Taken Branches / JAL / JALR
//   - Official RV32IM ISA (reuses riscv_rv32i_alu & riscv_rv32im_mdu!) + UART MMIO (0x10000000)

module riscv_rv32im_pipelined (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] total_cycles,
    output reg  [31:0] retired_instrs,
    output reg  [31:0] fwd_hits,
    output reg  [31:0] load_stalls,
    output reg  [31:0] br_flushes,
    output wire [31:0] x10_a0,
    output wire [31:0] x11_a1,
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte
);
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

    // 4 KB IMEM & 4 KB DMEM + 32 x 32-bit Register File
    reg [31:0] imem [0:1023];
    reg [31:0] dmem [0:1023];
    reg [31:0] regs [0:31];

    assign x10_a0 = regs[10];
    assign x11_a1 = regs[11];

    // ---- Pipeline Registers ----
    // IF -> ID
    reg        if_id_valid;
    reg [31:0] if_id_pc, if_id_instr;
    reg [31:0] pc;

    // ID -> EX
    reg        id_ex_valid, id_ex_reg_we, id_ex_is_load, id_ex_is_store;
    reg        id_ex_is_branch, id_ex_is_jal, id_ex_is_jalr, id_ex_is_lui, id_ex_is_auipc;
    reg        id_ex_is_m_ext, id_ex_is_sys, id_ex_alu_use_imm;
    reg [3:0]  id_ex_alu_op;
    reg [2:0]  id_ex_funct3;
    reg [4:0]  id_ex_rd, id_ex_rs1, id_ex_rs2;
    reg [31:0] id_ex_pc, id_ex_r1, id_ex_r2, id_ex_imm;

    // EX -> MEM
    reg        ex_mem_valid, ex_mem_reg_we, ex_mem_is_load, ex_mem_is_store, ex_mem_is_sys;
    reg [4:0]  ex_mem_rd;
    reg [31:0] ex_mem_alu_res, ex_mem_store_data;

    // MEM -> WB
    reg        mem_wb_valid, mem_wb_reg_we, mem_wb_is_sys;
    reg [4:0]  mem_wb_rd;
    reg [31:0] mem_wb_wdata;

    // ---- ID Stage Decode ----
    wire [6:0]  id_opcode = if_id_instr[6:0];
    wire [4:0]  id_rd     = if_id_instr[11:7];
    wire [2:0]  id_funct3 = if_id_instr[14:12];
    wire [4:0]  id_rs1    = if_id_instr[19:15];
    wire [4:0]  id_rs2    = if_id_instr[24:20];
    wire [6:0]  id_funct7 = if_id_instr[31:25];

    wire [31:0] id_imm_i = {{20{if_id_instr[31]}}, if_id_instr[31:20]};
    wire [31:0] id_imm_s = {{20{if_id_instr[31]}}, if_id_instr[31:25], if_id_instr[11:7]};
    wire [31:0] id_imm_b = {{19{if_id_instr[31]}}, if_id_instr[31], if_id_instr[7], if_id_instr[30:25], if_id_instr[11:8], 1'b0};
    wire [31:0] id_imm_u = {if_id_instr[31:12], 12'd0};
    wire [31:0] id_imm_j = {{11{if_id_instr[31]}}, if_id_instr[31], if_id_instr[19:12], if_id_instr[20], if_id_instr[30:21], 1'b0};

    wire [31:0] id_imm = (id_opcode == OP_STORE)  ? id_imm_s :
                         (id_opcode == OP_BRANCH) ? id_imm_b :
                         (id_opcode == OP_LUI || id_opcode == OP_AUIPC) ? id_imm_u :
                         (id_opcode == OP_JAL)    ? id_imm_j : id_imm_i;

    reg [3:0] id_alu_op;
    always @(*) begin
        if (id_opcode == OP_OP || id_opcode == OP_OPIMM) begin
            case (id_funct3)
                3'b000: id_alu_op = (id_opcode == OP_OP && id_funct7[5]) ? 4'd1 : 4'd0;
                3'b001: id_alu_op = 4'd2;
                3'b010: id_alu_op = 4'd3;
                3'b011: id_alu_op = 4'd4;
                3'b100: id_alu_op = 4'd5;
                3'b101: id_alu_op = id_funct7[5] ? 4'd7 : 4'd6;
                3'b110: id_alu_op = 4'd8;
                3'b111: id_alu_op = 4'd9;
            endcase
        end else begin
            id_alu_op = 4'd0;
        end
    end

    // Register File Read with WB-bypass (write-first semantics within same cycle)
    wire [31:0] id_r1_val = (id_rs1 == 5'd0) ? 32'd0 :
                            (mem_wb_valid && mem_wb_reg_we && mem_wb_rd == id_rs1) ? mem_wb_wdata :
                            regs[id_rs1];
    wire [31:0] id_r2_val = (id_rs2 == 5'd0) ? 32'd0 :
                            (mem_wb_valid && mem_wb_reg_we && mem_wb_rd == id_rs2) ? mem_wb_wdata :
                            regs[id_rs2];

    wire id_uses_rs1 = (id_opcode != OP_LUI) && (id_opcode != OP_AUIPC) && (id_opcode != OP_JAL) && (id_opcode != OP_SYSTEM);
    wire id_uses_rs2 = (id_opcode == OP_OP) || (id_opcode == OP_STORE) || (id_opcode == OP_BRANCH);

    // ---- Hardware Load-Use Hazard Detection ----
    wire load_use_hazard = if_id_valid && id_ex_valid && id_ex_is_load && (id_ex_rd != 5'd0) &&
                           ((id_uses_rs1 && id_ex_rd == id_rs1) || (id_uses_rs2 && id_ex_rd == id_rs2));

    // ---- EX Stage: Hardware Data Forwarding (EX->EX from ex_mem, MEM->EX from mem_wb) ----
    wire fwd_a_ex  = ex_mem_valid && ex_mem_reg_we && !ex_mem_is_load && (ex_mem_rd != 5'd0) && (ex_mem_rd == id_ex_rs1);
    wire fwd_a_mem = mem_wb_valid && mem_wb_reg_we && (mem_wb_rd != 5'd0) && (mem_wb_rd == id_ex_rs1);
    wire fwd_b_ex  = ex_mem_valid && ex_mem_reg_we && !ex_mem_is_load && (ex_mem_rd != 5'd0) && (ex_mem_rd == id_ex_rs2);
    wire fwd_b_mem = mem_wb_valid && mem_wb_reg_we && (mem_wb_rd != 5'd0) && (mem_wb_rd == id_ex_rs2);

    wire [31:0] ex_op_a = fwd_a_ex  ? ex_mem_alu_res :
                          fwd_a_mem ? mem_wb_wdata   : id_ex_r1;
    wire [31:0] ex_op_b = fwd_b_ex  ? ex_mem_alu_res :
                          fwd_b_mem ? mem_wb_wdata   : id_ex_r2;

    wire [31:0] alu_b_in = id_ex_alu_use_imm ? id_ex_imm : ex_op_b;
    wire [31:0] alu_y, mdu_y;
    riscv_rv32i_alu  u_alu (.alu_op(id_ex_alu_op), .a(ex_op_a), .b(alu_b_in), .y(alu_y));
    riscv_rv32im_mdu u_mdu (.funct3(id_ex_funct3), .a(ex_op_a), .b(ex_op_b),  .y(mdu_y));

    wire [31:0] ex_result = id_ex_is_lui   ? id_ex_imm :
                            id_ex_is_auipc ? (id_ex_pc + id_ex_imm) :
                            (id_ex_is_jal || id_ex_is_jalr) ? (id_ex_pc + 32'd4) :
                            id_ex_is_m_ext ? mdu_y : alu_y;

    reg ex_br_cond;
    always @(*) begin
        case (id_ex_funct3)
            3'b000: ex_br_cond = (ex_op_a == ex_op_b);
            3'b001: ex_br_cond = (ex_op_a != ex_op_b);
            3'b100: ex_br_cond = ($signed(ex_op_a) <  $signed(ex_op_b));
            3'b101: ex_br_cond = ($signed(ex_op_a) >= $signed(ex_op_b));
            3'b110: ex_br_cond = (ex_op_a <  ex_op_b);
            3'b111: ex_br_cond = (ex_op_a >= ex_op_b);
            default: ex_br_cond = 1'b0;
        endcase
    end

    wire ex_take_branch = id_ex_valid && ((id_ex_is_branch && ex_br_cond) || id_ex_is_jal || id_ex_is_jalr);
    wire [31:0] ex_target_pc = id_ex_is_jalr ? ((ex_op_a + id_ex_imm) & ~32'd1) : (id_ex_pc + id_ex_imm);

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 32'd0; halted <= 1'b0;
            total_cycles <= 32'd0; retired_instrs <= 32'd0;
            fwd_hits <= 32'd0; load_stalls <= 32'd0; br_flushes <= 32'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            if_id_valid <= 1'b0; if_id_pc <= 32'd0; if_id_instr <= 32'd0;
            id_ex_valid <= 1'b0; id_ex_reg_we <= 1'b0; id_ex_is_load <= 1'b0; id_ex_is_store <= 1'b0;
            id_ex_is_branch <= 1'b0; id_ex_is_jal <= 1'b0; id_ex_is_jalr <= 1'b0;
            id_ex_is_lui <= 1'b0; id_ex_is_auipc <= 1'b0; id_ex_is_m_ext <= 1'b0;
            id_ex_is_sys <= 1'b0; id_ex_alu_use_imm <= 1'b0;
            id_ex_alu_op <= 4'd0; id_ex_funct3 <= 3'd0;
            id_ex_rd <= 5'd0; id_ex_rs1 <= 5'd0; id_ex_rs2 <= 5'd0;
            id_ex_pc <= 32'd0; id_ex_r1 <= 32'd0; id_ex_r2 <= 32'd0; id_ex_imm <= 32'd0;
            ex_mem_valid <= 1'b0; ex_mem_reg_we <= 1'b0; ex_mem_is_load <= 1'b0;
            ex_mem_is_store <= 1'b0; ex_mem_is_sys <= 1'b0;
            ex_mem_rd <= 5'd0; ex_mem_alu_res <= 32'd0; ex_mem_store_data <= 32'd0;
            mem_wb_valid <= 1'b0; mem_wb_reg_we <= 1'b0; mem_wb_is_sys <= 1'b0;
            mem_wb_rd <= 5'd0; mem_wb_wdata <= 32'd0;
            for (i = 0; i < 32; i = i + 1) regs[i] <= 32'd0;
        end else if (!halted) begin
            total_cycles  <= total_cycles + 32'd1;
            uart_tx_valid <= 1'b0;

            // ---- Stage 5: WB ----
            if (mem_wb_valid) begin
                retired_instrs <= retired_instrs + 32'd1;
                if (mem_wb_reg_we && mem_wb_rd != 5'd0)
                    regs[mem_wb_rd] <= mem_wb_wdata;
                if (mem_wb_is_sys)
                    halted <= 1'b1;
            end
            regs[0] <= 32'd0;

            // ---- Stage 4: MEM ----
            mem_wb_valid  <= ex_mem_valid;
            mem_wb_reg_we <= ex_mem_reg_we;
            mem_wb_is_sys <= ex_mem_is_sys;
            mem_wb_rd     <= ex_mem_rd;
            if (ex_mem_valid && ex_mem_is_load) begin
                mem_wb_wdata <= dmem[ex_mem_alu_res[11:2]];
            end else begin
                mem_wb_wdata <= ex_mem_alu_res;
            end
            if (ex_mem_valid && ex_mem_is_store) begin
                if (ex_mem_alu_res == 32'h1000_0000) begin
                    uart_tx_valid <= 1'b1;
                    uart_tx_byte  <= ex_mem_store_data[7:0];
                end else begin
                    dmem[ex_mem_alu_res[11:2]] <= ex_mem_store_data;
                end
            end

            // ---- Stage 3: EX ----
            if (id_ex_valid && (fwd_a_ex || fwd_a_mem || fwd_b_ex || fwd_b_mem))
                fwd_hits <= fwd_hits + 32'd1;

            ex_mem_valid      <= id_ex_valid;
            ex_mem_reg_we     <= id_ex_reg_we;
            ex_mem_is_load    <= id_ex_is_load;
            ex_mem_is_store   <= id_ex_is_store;
            ex_mem_is_sys     <= id_ex_is_sys;
            ex_mem_rd         <= id_ex_rd;
            ex_mem_alu_res    <= ex_result;
            ex_mem_store_data <= ex_op_b;

            // ---- Stage 1 & 2: IF & ID (with Control Flush & Load-Use Stall!) ----
            if (ex_take_branch) begin
                br_flushes  <= br_flushes + 32'd1;
                pc          <= ex_target_pc;
                if_id_valid <= 1'b0;
                id_ex_valid <= 1'b0;
            end else if (load_use_hazard) begin
                load_stalls <= load_stalls + 32'd1;
                // Hold PC and IF/ID, inject bubble into ID/EX
                id_ex_valid <= 1'b0;
            end else begin
                // Advance IF -> ID
                if_id_valid <= 1'b1;
                if_id_pc    <= pc;
                if_id_instr <= imem[pc[11:2]];
                pc          <= pc + 32'd4;

                // Advance ID -> EX
                id_ex_valid       <= if_id_valid;
                id_ex_pc          <= if_id_pc;
                id_ex_r1          <= id_r1_val;
                id_ex_r2          <= id_r2_val;
                id_ex_imm         <= id_imm;
                id_ex_rd          <= id_rd;
                id_ex_rs1         <= id_rs1;
                id_ex_rs2         <= id_rs2;
                id_ex_funct3      <= id_funct3;
                id_ex_alu_op      <= id_alu_op;
                id_ex_is_load     <= (id_opcode == OP_LOAD);
                id_ex_is_store    <= (id_opcode == OP_STORE);
                id_ex_is_branch   <= (id_opcode == OP_BRANCH);
                id_ex_is_jal      <= (id_opcode == OP_JAL);
                id_ex_is_jalr     <= (id_opcode == OP_JALR);
                id_ex_is_lui      <= (id_opcode == OP_LUI);
                id_ex_is_auipc    <= (id_opcode == OP_AUIPC);
                id_ex_is_m_ext    <= (id_opcode == OP_OP) && (id_funct7 == 7'b0000001);
                id_ex_is_sys      <= (id_opcode == OP_SYSTEM);
                id_ex_alu_use_imm <= (id_opcode == OP_OPIMM) || (id_opcode == OP_LOAD) || (id_opcode == OP_STORE);
                id_ex_reg_we      <= (id_opcode == OP_LUI) || (id_opcode == OP_AUIPC) ||
                                     (id_opcode == OP_JAL) || (id_opcode == OP_JALR)  ||
                                     (id_opcode == OP_LOAD) || (id_opcode == OP_OPIMM) || (id_opcode == OP_OP);
            end
        end
    end
endmodule

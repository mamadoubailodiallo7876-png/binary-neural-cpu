// Synthesizable 5-Stage Pipelined RISC-V RV32IM Processor Core with:
//   - 64-Entry Branch Target Buffer (BTB) + 2-Bit Saturating Branch Predictor (BHT)
//   - Full EX->EX & MEM->EX Hardware Data Forwarding
//   - Load-Use Hazard Detection & Misprediction-Only Pipeline Flush!

module riscv_rv32im_bp (
    input  wire        clk,
    input  wire        rst,
    input  wire        bp_en,          // 1 = Enable 64-entry BTB + 2-bit BP, 0 = Always Not-Taken
    output reg         halted,
    output reg  [31:0] total_cycles,
    output reg  [31:0] retired_instrs,
    output reg  [31:0] bp_total,
    output reg  [31:0] bp_correct,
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

    reg [31:0] imem [0:1023];
    reg [31:0] dmem [0:1023];
    reg [31:0] regs [0:31];

    // ---- 64-Entry BTB + 2-Bit Saturating Branch History Table ----
    reg        btb_valid  [0:63];
    reg [3:0]  btb_tag    [0:63];
    reg [31:0] btb_target [0:63];
    reg [1:0]  bht        [0:63]; // 00=SNT, 01=WNT, 10=WT, 11=ST

    assign x10_a0 = regs[10];
    assign x11_a1 = regs[11];

    // Pipeline Registers
    reg        if_id_valid, if_id_pred_taken;
    reg [31:0] if_id_pc, if_id_instr, if_id_pred_target;
    reg [31:0] pc;

    reg        id_ex_valid, id_ex_reg_we, id_ex_is_load, id_ex_is_store;
    reg        id_ex_is_branch, id_ex_is_jal, id_ex_is_jalr, id_ex_is_lui, id_ex_is_auipc;
    reg        id_ex_is_m_ext, id_ex_is_sys, id_ex_alu_use_imm, id_ex_pred_taken;
    reg [3:0]  id_ex_alu_op;
    reg [2:0]  id_ex_funct3;
    reg [4:0]  id_ex_rd, id_ex_rs1, id_ex_rs2;
    reg [31:0] id_ex_pc, id_ex_r1, id_ex_r2, id_ex_imm, id_ex_pred_target;

    reg        ex_mem_valid, ex_mem_reg_we, ex_mem_is_load, ex_mem_is_store, ex_mem_is_sys;
    reg [4:0]  ex_mem_rd;
    reg [31:0] ex_mem_alu_res, ex_mem_store_data;

    reg        mem_wb_valid, mem_wb_reg_we, mem_wb_is_sys;
    reg [4:0]  mem_wb_rd;
    reg [31:0] mem_wb_wdata;

    // ---- IF Stage: BTB + 2-Bit Prediction (0-cycle taken branch!) ----
    wire [5:0]  if_idx        = pc[7:2];
    wire [3:0]  if_tag        = pc[11:8];
    wire        if_btb_hit    = btb_valid[if_idx] && (btb_tag[if_idx] == if_tag);
    wire        if_pred_taken = bp_en && if_btb_hit && bht[if_idx][1];
    wire [31:0] if_pred_tgt   = if_pred_taken ? btb_target[if_idx] : (pc + 32'd4);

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

    wire [31:0] id_r1_val = (id_rs1 == 5'd0) ? 32'd0 :
                            (mem_wb_valid && mem_wb_reg_we && mem_wb_rd == id_rs1) ? mem_wb_wdata : regs[id_rs1];
    wire [31:0] id_r2_val = (id_rs2 == 5'd0) ? 32'd0 :
                            (mem_wb_valid && mem_wb_reg_we && mem_wb_rd == id_rs2) ? mem_wb_wdata : regs[id_rs2];

    wire id_uses_rs1 = (id_opcode != OP_LUI) && (id_opcode != OP_AUIPC) && (id_opcode != OP_JAL) && (id_opcode != OP_SYSTEM);
    wire id_uses_rs2 = (id_opcode == OP_OP) || (id_opcode == OP_STORE) || (id_opcode == OP_BRANCH);

    wire load_use_hazard = if_id_valid && id_ex_valid && id_ex_is_load && (id_ex_rd != 5'd0) &&
                           ((id_uses_rs1 && id_ex_rd == id_rs1) || (id_uses_rs2 && id_ex_rd == id_rs2));

    // ---- EX Stage: Forwarding + ALU/MDU + Branch Verification ----
    wire fwd_a_ex  = ex_mem_valid && ex_mem_reg_we && !ex_mem_is_load && (ex_mem_rd != 5'd0) && (ex_mem_rd == id_ex_rs1);
    wire fwd_a_mem = mem_wb_valid && mem_wb_reg_we && (mem_wb_rd != 5'd0) && (mem_wb_rd == id_ex_rs1);
    wire fwd_b_ex  = ex_mem_valid && ex_mem_reg_we && !ex_mem_is_load && (ex_mem_rd != 5'd0) && (ex_mem_rd == id_ex_rs2);
    wire fwd_b_mem = mem_wb_valid && mem_wb_reg_we && (mem_wb_rd != 5'd0) && (mem_wb_rd == id_ex_rs2);

    wire [31:0] ex_op_a = fwd_a_ex  ? ex_mem_alu_res : fwd_a_mem ? mem_wb_wdata : id_ex_r1;
    wire [31:0] ex_op_b = fwd_b_ex  ? ex_mem_alu_res : fwd_b_mem ? mem_wb_wdata : id_ex_r2;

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

    wire        ex_is_ctrl    = id_ex_valid && (id_ex_is_branch || id_ex_is_jal || id_ex_is_jalr);
    wire        ex_take       = id_ex_valid && ((id_ex_is_branch && ex_br_cond) || id_ex_is_jal || id_ex_is_jalr);
    wire [31:0] ex_target_pc  = id_ex_is_jalr ? ((ex_op_a + id_ex_imm) & ~32'd1) : (id_ex_pc + id_ex_imm);
    wire [31:0] ex_actual_nxt = ex_take ? ex_target_pc : (id_ex_pc + 32'd4);
    wire        ex_mispred    = id_ex_valid && ((ex_take != id_ex_pred_taken) || (ex_take && (ex_target_pc != id_ex_pred_target)));
    wire [5:0]  ex_idx        = id_ex_pc[7:2];
    wire [3:0]  ex_tag        = id_ex_pc[11:8];

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 32'd0; halted <= 1'b0;
            total_cycles <= 32'd0; retired_instrs <= 32'd0;
            bp_total <= 32'd0; bp_correct <= 32'd0; br_flushes <= 32'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            if_id_valid <= 1'b0; if_id_pc <= 32'd0; if_id_instr <= 32'd0;
            if_id_pred_taken <= 1'b0; if_id_pred_target <= 32'd0;
            id_ex_valid <= 1'b0; id_ex_reg_we <= 1'b0; id_ex_is_load <= 1'b0; id_ex_is_store <= 1'b0;
            id_ex_is_branch <= 1'b0; id_ex_is_jal <= 1'b0; id_ex_is_jalr <= 1'b0;
            id_ex_is_lui <= 1'b0; id_ex_is_auipc <= 1'b0; id_ex_is_m_ext <= 1'b0;
            id_ex_is_sys <= 1'b0; id_ex_alu_use_imm <= 1'b0;
            id_ex_pred_taken <= 1'b0; id_ex_pred_target <= 32'd0;
            id_ex_alu_op <= 4'd0; id_ex_funct3 <= 3'd0;
            id_ex_rd <= 5'd0; id_ex_rs1 <= 5'd0; id_ex_rs2 <= 5'd0;
            id_ex_pc <= 32'd0; id_ex_r1 <= 32'd0; id_ex_r2 <= 32'd0; id_ex_imm <= 32'd0;
            ex_mem_valid <= 1'b0; ex_mem_reg_we <= 1'b0; ex_mem_is_load <= 1'b0;
            ex_mem_is_store <= 1'b0; ex_mem_is_sys <= 1'b0;
            ex_mem_rd <= 5'd0; ex_mem_alu_res <= 32'd0; ex_mem_store_data <= 32'd0;
            mem_wb_valid <= 1'b0; mem_wb_reg_we <= 1'b0; mem_wb_is_sys <= 1'b0;
            mem_wb_rd <= 5'd0; mem_wb_wdata <= 32'd0;
            for (i = 0; i < 32; i = i + 1) regs[i] <= 32'd0;
            for (i = 0; i < 64; i = i + 1) begin
                btb_valid[i]  <= 1'b0;
                btb_tag[i]    <= 4'd0;
                btb_target[i] <= 32'd0;
                bht[i]        <= 2'b01; // Weakly Not-Taken
            end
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
            if (ex_mem_valid && ex_mem_is_load)
                mem_wb_wdata <= dmem[ex_mem_alu_res[11:2]];
            else
                mem_wb_wdata <= ex_mem_alu_res;
            if (ex_mem_valid && ex_mem_is_store) begin
                if (ex_mem_alu_res == 32'h1000_0000) begin
                    uart_tx_valid <= 1'b1;
                    uart_tx_byte  <= ex_mem_store_data[7:0];
                end else begin
                    dmem[ex_mem_alu_res[11:2]] <= ex_mem_store_data;
                end
            end

            // ---- Stage 3: EX + Train BTB & 2-Bit Saturating BHT ----
            if (ex_is_ctrl) begin
                bp_total <= bp_total + 32'd1;
                if (!ex_mispred) bp_correct <= bp_correct + 32'd1;
                if (bp_en) begin
                    if (ex_take) begin
                        btb_valid[ex_idx]  <= 1'b1;
                        btb_tag[ex_idx]    <= ex_tag;
                        btb_target[ex_idx] <= ex_target_pc;
                        if (bht[ex_idx] != 2'b11) bht[ex_idx] <= bht[ex_idx] + 2'd1;
                    end else begin
                        if (bht[ex_idx] != 2'b00) bht[ex_idx] <= bht[ex_idx] - 2'd1;
                    end
                end
            end

            ex_mem_valid      <= id_ex_valid;
            ex_mem_reg_we     <= id_ex_reg_we;
            ex_mem_is_load    <= id_ex_is_load;
            ex_mem_is_store   <= id_ex_is_store;
            ex_mem_is_sys     <= id_ex_is_sys;
            ex_mem_rd         <= id_ex_rd;
            ex_mem_alu_res    <= ex_result;
            ex_mem_store_data <= ex_op_b;

            // ---- Stage 1 & 2: IF & ID (Flush ONLY on Misprediction!) ----
            if (ex_mispred) begin
                br_flushes  <= br_flushes + 32'd1;
                pc          <= ex_actual_nxt;
                if_id_valid <= 1'b0;
                id_ex_valid <= 1'b0;
            end else if (load_use_hazard) begin
                id_ex_valid <= 1'b0;
            end else begin
                if_id_valid       <= 1'b1;
                if_id_pc          <= pc;
                if_id_instr       <= imem[pc[11:2]];
                if_id_pred_taken  <= if_pred_taken;
                if_id_pred_target <= if_pred_tgt;
                pc                <= if_pred_tgt;

                id_ex_valid       <= if_id_valid;
                id_ex_pc          <= if_id_pc;
                id_ex_pred_taken  <= if_id_pred_taken;
                id_ex_pred_target <= if_id_pred_target;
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

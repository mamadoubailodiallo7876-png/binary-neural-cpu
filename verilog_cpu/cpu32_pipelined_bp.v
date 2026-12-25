// Synthesizable 5-Stage Pipelined 32-bit RISC CPU with 2-Bit Branch Predictor + 64-entry BTB
// Eliminates branch flush penalties on predictable loops (0-cycle taken branch on BTB hit!)
module cpu32_pipelined_bp (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] cycle_count,
    output reg  [31:0] retired_count,
    output reg  [31:0] stall_count,
    output reg  [31:0] flush_count,
    output reg  [31:0] bp_hits,
    output reg  [31:0] bp_misses,
    output wire [31:0] out_r0,
    output wire [31:0] out_r1
);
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

    reg [31:0] imem [0:255];
    reg [31:0] dmem [0:255];
    reg [31:0] regs [0:7];
    reg [7:0]  pc;
    reg [7:0]  sp;
    reg        zf, lt, gt;

    // 64-entry Branch Target Buffer (BTB) + 2-bit Saturating Counter Table (BHT)
    reg        btb_valid  [0:63];
    reg [1:0]  btb_tag    [0:63];
    reg [7:0]  btb_target [0:63];
    reg [1:0]  bht        [0:63]; // 00=SNT, 01=WNT, 10=WT, 11=ST

    assign out_r0 = regs[0];
    assign out_r1 = regs[1];

    // Pipeline registers
    reg        if_id_valid;
    reg [7:0]  if_id_pc;
    reg [31:0] if_id_instr;
    reg        if_id_pred_taken;
    reg [7:0]  if_id_pred_target;

    reg        id_ex_valid;
    reg [7:0]  id_ex_pc;
    reg [4:0]  id_ex_op;
    reg [2:0]  id_ex_rd, id_ex_ra, id_ex_rb;
    reg [31:0] id_ex_imm;
    reg [31:0] id_ex_val_a, id_ex_val_b;
    reg        id_ex_uses_ra, id_ex_uses_rb;
    reg        id_ex_reg_write;
    reg        id_ex_is_load;
    reg        id_ex_pred_taken;
    reg [7:0]  id_ex_pred_target;

    reg        ex_mem_valid;
    reg [4:0]  ex_mem_op;
    reg [2:0]  ex_mem_rd;
    reg [31:0] ex_mem_alu_res;
    reg [31:0] ex_mem_store_val;
    reg [7:0]  ex_mem_addr;
    reg        ex_mem_reg_write;
    reg        ex_mem_is_load;

    reg        mem_wb_valid;
    reg [4:0]  mem_wb_op;
    reg [2:0]  mem_wb_rd;
    reg [31:0] mem_wb_data;
    reg        mem_wb_reg_write;

    // =========================================================================
    // STAGE 1 (IF): BTB + 2-bit BHT LOOKUP
    // =========================================================================
    wire [5:0] if_idx         = pc[5:0];
    wire       if_btb_hit     = btb_valid[if_idx] && (btb_tag[if_idx] == pc[7:6]);
    wire       if_pred_taken  = if_btb_hit && bht[if_idx][1];
    wire [7:0] if_pred_target = btb_target[if_idx];

    // =========================================================================
    // STAGE 2 (ID): DECODE + WB->ID BYPASS + LOAD-USE HAZARD
    // =========================================================================
    wire [4:0]  id_op  = if_id_instr[31:27];
    wire [2:0]  id_rd  = if_id_instr[26:24];
    wire [2:0]  id_ra  = if_id_instr[23:21];
    wire [2:0]  id_rb  = if_id_instr[20:18];
    wire [31:0] id_imm = {14'd0, if_id_instr[17:0]};

    wire id_uses_ra = (id_op == OP_MOV)  || (id_op == OP_ADD)  || (id_op == OP_ADDI) ||
                      (id_op == OP_SUB)  || (id_op == OP_SUBI) || (id_op == OP_MUL)  ||
                      (id_op == OP_DIV)  || (id_op == OP_MOD)  || (id_op == OP_AND)  ||
                      (id_op == OP_OR)   || (id_op == OP_XOR)  || (id_op == OP_SHL)  ||
                      (id_op == OP_SHR)  || (id_op == OP_LOAD) || (id_op == OP_STORE)||
                      (id_op == OP_CMP)  || (id_op == OP_CMPI) || (id_op == OP_PUSH);

    wire id_uses_rb = (id_op == OP_ADD)  || (id_op == OP_SUB)  || (id_op == OP_MUL)  ||
                      (id_op == OP_DIV)  || (id_op == OP_MOD)  || (id_op == OP_AND)  ||
                      (id_op == OP_OR)   || (id_op == OP_XOR)  || (id_op == OP_STORE)||
                      (id_op == OP_CMP);

    wire id_reg_write = (id_op == OP_MOVI) || (id_op == OP_MOV)  || (id_op == OP_ADD)  ||
                        (id_op == OP_ADDI) || (id_op == OP_SUB)  || (id_op == OP_SUBI) ||
                        (id_op == OP_MUL)  || (id_op == OP_DIV)  || (id_op == OP_MOD)  ||
                        (id_op == OP_AND)  || (id_op == OP_OR)   || (id_op == OP_XOR)  ||
                        (id_op == OP_SHL)  || (id_op == OP_SHR)  || (id_op == OP_LOAD) ||
                        (id_op == OP_POP);

    wire id_is_load = (id_op == OP_LOAD) || (id_op == OP_POP);

    wire [31:0] id_val_a = (mem_wb_valid && mem_wb_reg_write && (mem_wb_rd == id_ra)) ? mem_wb_data : regs[id_ra];
    wire [31:0] id_val_b = (mem_wb_valid && mem_wb_reg_write && (mem_wb_rd == id_rb)) ? mem_wb_data : regs[id_rb];

    wire load_use_hazard = if_id_valid && id_ex_valid && id_ex_is_load &&
                           ((id_uses_ra && (id_ex_rd == id_ra)) ||
                            (id_uses_rb && (id_ex_rd == id_rb)));

    // =========================================================================
    // STAGE 3 (EX): FORWARDING + ALU + BRANCH PREDICTOR VERIFICATION
    // =========================================================================
    reg [31:0] fwd_a, fwd_b;
    always @(*) begin
        if (ex_mem_valid && ex_mem_reg_write && !ex_mem_is_load && (ex_mem_rd == id_ex_ra))
            fwd_a = ex_mem_alu_res;
        else if (mem_wb_valid && mem_wb_reg_write && (mem_wb_rd == id_ex_ra))
            fwd_a = mem_wb_data;
        else
            fwd_a = id_ex_val_a;

        if (ex_mem_valid && ex_mem_reg_write && !ex_mem_is_load && (ex_mem_rd == id_ex_rb))
            fwd_b = ex_mem_alu_res;
        else if (mem_wb_valid && mem_wb_reg_write && (mem_wb_rd == id_ex_rb))
            fwd_b = mem_wb_data;
        else
            fwd_b = id_ex_val_b;
    end

    reg [3:0]  alu_op;
    reg [31:0] alu_in_b;
    wire [31:0] alu_res;

    always @(*) begin
        alu_op   = 4'd0;
        alu_in_b = fwd_b;
        case (id_ex_op)
            OP_ADD:  begin alu_op = 4'd0; alu_in_b = fwd_b;     end
            OP_ADDI: begin alu_op = 4'd0; alu_in_b = id_ex_imm; end
            OP_SUB:  begin alu_op = 4'd1; alu_in_b = fwd_b;     end
            OP_SUBI: begin alu_op = 4'd1; alu_in_b = id_ex_imm; end
            OP_MUL:  begin alu_op = 4'd2; alu_in_b = fwd_b;     end
            OP_DIV:  begin alu_op = 4'd3; alu_in_b = fwd_b;     end
            OP_MOD:  begin alu_op = 4'd4; alu_in_b = fwd_b;     end
            OP_AND:  begin alu_op = 4'd5; alu_in_b = fwd_b;     end
            OP_OR:   begin alu_op = 4'd6; alu_in_b = fwd_b;     end
            OP_XOR:  begin alu_op = 4'd7; alu_in_b = fwd_b;     end
            OP_SHL:  begin alu_op = 4'd8; alu_in_b = id_ex_imm; end
            OP_SHR:  begin alu_op = 4'd9; alu_in_b = id_ex_imm; end
            default: begin alu_op = 4'd0; alu_in_b = fwd_b;     end
        endcase
    end

    alu32 u_alu (.a(fwd_a), .b(alu_in_b), .alu_op(alu_op), .result(alu_res));

    reg [31:0] ex_result;
    always @(*) begin
        case (id_ex_op)
            OP_MOVI: ex_result = id_ex_imm;
            OP_MOV:  ex_result = fwd_a;
            default: ex_result = alu_res;
        endcase
    end

    wire ex_is_branch = id_ex_valid && (
        (id_ex_op == OP_JMP)  || (id_ex_op == OP_CALL) ||
        (id_ex_op == OP_JZ)   || (id_ex_op == OP_JNZ)  ||
        (id_ex_op == OP_JGT)  || (id_ex_op == OP_JLT)
    );
    wire ex_actual_taken = id_ex_valid && (
        (id_ex_op == OP_JMP)  || (id_ex_op == OP_CALL) ||
        (id_ex_op == OP_JZ  && zf)  || (id_ex_op == OP_JNZ && !zf) ||
        (id_ex_op == OP_JGT && gt)  || (id_ex_op == OP_JLT && lt)
    );
    wire [7:0] ex_actual_target = id_ex_imm[7:0];

    // Misprediction if (pred_taken != actual_taken) or (taken && target mismatch) or non-branch predicted taken
    wire ex_mispredict = id_ex_valid && (
        (ex_actual_taken != id_ex_pred_taken) ||
        (ex_actual_taken && (ex_actual_target != id_ex_pred_target))
    );
    wire [7:0] ex_correct_pc = ex_actual_taken ? ex_actual_target : (id_ex_pc + 8'd1);

    wire mem_ret_taken = ex_mem_valid && (ex_mem_op == OP_RET);
    wire [7:0] mem_ret_target = dmem[ex_mem_addr][7:0];

    // =========================================================================
    // SEQUENTIAL PIPELINE + 2-BIT PREDICTOR UPDATE
    // =========================================================================
    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 8'd0; sp <= 8'd255;
            zf <= 1'b0; lt <= 1'b0; gt <= 1'b0;
            halted <= 1'b0;
            cycle_count <= 32'd0; retired_count <= 32'd0;
            stall_count <= 32'd0; flush_count <= 32'd0;
            bp_hits <= 32'd0; bp_misses <= 32'd0;
            if_id_valid <= 1'b0; id_ex_valid <= 1'b0;
            ex_mem_valid <= 1'b0; mem_wb_valid <= 1'b0;
            for (i = 0; i < 8; i = i + 1) regs[i] <= 32'd0;
            for (i = 0; i < 64; i = i + 1) begin
                btb_valid[i] <= 1'b0;
                btb_tag[i] <= 2'd0;
                btb_target[i] <= 8'd0;
                bht[i] <= 2'b01; // Initialize weakly not-taken
            end
        end else if (!halted) begin
            cycle_count <= cycle_count + 32'd1;

            // STAGE 5: WB
            if (mem_wb_valid) begin
                if (mem_wb_op == OP_HALT) begin
                    halted <= 1'b1;
                end else begin
                    retired_count <= retired_count + 32'd1;
                    if (mem_wb_reg_write) regs[mem_wb_rd] <= mem_wb_data;
                end
            end

            // STAGE 4: MEM -> MEM/WB
            mem_wb_valid     <= ex_mem_valid;
            mem_wb_op        <= ex_mem_op;
            mem_wb_rd        <= ex_mem_rd;
            mem_wb_reg_write <= ex_mem_reg_write;
            if (ex_mem_valid) begin
                case (ex_mem_op)
                    OP_LOAD, OP_POP: mem_wb_data <= dmem[ex_mem_addr];
                    OP_STORE, OP_PUSH, OP_CALL: begin
                        dmem[ex_mem_addr] <= ex_mem_store_val;
                        mem_wb_data       <= ex_mem_alu_res;
                    end
                    default: mem_wb_data <= ex_mem_alu_res;
                endcase
            end

            // STAGE 3: EX -> EX/MEM + BHT/BTB UPDATE
            if (mem_ret_taken) begin
                ex_mem_valid <= 1'b0;
                id_ex_valid  <= 1'b0;
                if_id_valid  <= 1'b0;
                pc           <= mem_ret_target;
                flush_count  <= flush_count + 32'd1;
            end else begin
                ex_mem_valid     <= id_ex_valid;
                ex_mem_op        <= id_ex_op;
                ex_mem_rd        <= id_ex_rd;
                ex_mem_alu_res   <= ex_result;
                ex_mem_reg_write <= id_ex_reg_write;
                ex_mem_is_load   <= id_ex_is_load;

                // Update 2-bit branch predictor & BTB
                if (ex_is_branch) begin
                    if (ex_mispredict) bp_misses <= bp_misses + 32'd1;
                    else               bp_hits   <= bp_hits + 32'd1;

                    if (ex_actual_taken) begin
                        btb_valid[id_ex_pc[5:0]]  <= 1'b1;
                        btb_tag[id_ex_pc[5:0]]    <= id_ex_pc[7:6];
                        btb_target[id_ex_pc[5:0]] <= ex_actual_target;
                        if (bht[id_ex_pc[5:0]] != 2'b11)
                            bht[id_ex_pc[5:0]] <= bht[id_ex_pc[5:0]] + 2'b01;
                    end else begin
                        if (bht[id_ex_pc[5:0]] != 2'b00)
                            bht[id_ex_pc[5:0]] <= bht[id_ex_pc[5:0]] - 2'b01;
                    end
                end

                if (id_ex_valid) begin
                    case (id_ex_op)
                        OP_CMP: begin
                            zf <= (fwd_a == fwd_b); lt <= (fwd_a < fwd_b); gt <= (fwd_a > fwd_b);
                        end
                        OP_CMPI: begin
                            zf <= (fwd_a == id_ex_imm); lt <= (fwd_a < id_ex_imm); gt <= (fwd_a > id_ex_imm);
                        end
                        OP_LOAD: ex_mem_addr <= fwd_a[7:0];
                        OP_STORE: begin
                            ex_mem_addr <= fwd_b[7:0]; ex_mem_store_val <= fwd_a;
                        end
                        OP_PUSH: begin
                            ex_mem_addr <= sp; ex_mem_store_val <= fwd_a; sp <= sp - 8'd1;
                        end
                        OP_CALL: begin
                            ex_mem_addr <= sp; ex_mem_store_val <= {24'd0, id_ex_pc + 8'd1}; sp <= sp - 8'd1;
                        end
                        OP_POP, OP_RET: begin
                            ex_mem_addr <= sp + 8'd1; sp <= sp + 8'd1;
                        end
                        default: ;
                    endcase
                end

                // STAGE 1 & 2: IF & ID
                if (ex_mispredict) begin
                    id_ex_valid <= 1'b0;
                    if_id_valid <= 1'b0;
                    pc          <= ex_correct_pc;
                    flush_count <= flush_count + 32'd1;
                end else if (load_use_hazard) begin
                    id_ex_valid <= 1'b0;
                    stall_count <= stall_count + 32'd1;
                end else begin
                    id_ex_valid       <= if_id_valid;
                    id_ex_pc          <= if_id_pc;
                    id_ex_op          <= id_op;
                    id_ex_rd          <= id_rd;
                    id_ex_ra          <= id_ra;
                    id_ex_rb          <= id_rb;
                    id_ex_imm         <= id_imm;
                    id_ex_val_a       <= id_val_a;
                    id_ex_val_b       <= id_val_b;
                    id_ex_uses_ra     <= id_uses_ra;
                    id_ex_uses_rb     <= id_uses_rb;
                    id_ex_reg_write   <= id_reg_write;
                    id_ex_is_load     <= id_is_load;
                    id_ex_pred_taken  <= if_id_pred_taken;
                    id_ex_pred_target <= if_id_pred_target;

                    if_id_valid       <= 1'b1;
                    if_id_pc          <= pc;
                    if_id_instr       <= imem[pc];
                    if_id_pred_taken  <= if_pred_taken;
                    if_id_pred_target <= if_pred_target;
                    pc                <= if_pred_taken ? if_pred_target : (pc + 8'd1);
                end
            end
        end
    end
endmodule

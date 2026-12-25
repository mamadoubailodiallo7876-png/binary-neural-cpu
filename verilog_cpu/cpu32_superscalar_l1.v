// Synthesizable 2-Way Superscalar (Dual-Issue) 32-bit RISC CPU with Direct-Mapped L1 Data Cache
// Executes up to 2 independent instructions per clock cycle using 2 parallel 32-bit ALUs (u_alu0, u_alu1)
// Includes a 32-entry Direct-Mapped L1 Data Cache (1-cycle hit, 4-cycle miss penalty to main RAM)
module cpu32_superscalar_l1 (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] cycle_count,
    output reg  [31:0] retired_count,
    output reg  [31:0] dual_issue_count,
    output reg  [31:0] l1_hits,
    output reg  [31:0] l1_misses,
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

    // Memories & Registers
    reg [31:0] imem [0:255];
    reg [31:0] dmem [0:255];      // Backing main RAM
    reg [31:0] regs [0:7];
    reg [7:0]  pc, sp;
    reg        zf, lt, gt;

    // 32-entry Direct-Mapped L1 Data Cache (index = addr[4:0], tag = addr[7:5])
    reg        l1_valid [0:31];
    reg [2:0]  l1_tag   [0:31];
    reg [31:0] l1_data  [0:31];
    reg [2:0]  miss_timer;        // 4-cycle DRAM refill latency on L1 miss

    assign out_r0 = regs[0];
    assign out_r1 = regs[1];

    // Fetch 2 instructions simultaneously (Dual-Issue Window)
    wire [31:0] instr0 = imem[pc];
    wire [31:0] instr1 = (pc < 8'd255) ? imem[pc + 8'd1] : 32'd0;

    wire [4:0]  op0  = instr0[31:27];
    wire [2:0]  rd0  = instr0[26:24];
    wire [2:0]  ra0  = instr0[23:21];
    wire [2:0]  rb0  = instr0[20:18];
    wire [31:0] imm0 = {14'd0, instr0[17:0]};

    wire [4:0]  op1  = instr1[31:27];
    wire [2:0]  rd1  = instr1[26:24];
    wire [2:0]  ra1  = instr1[23:21];
    wire [2:0]  rb1  = instr1[20:18];
    wire [31:0] imm1 = {14'd0, instr1[17:0]};

    // Helper classifications for Dual-Issue Dependency Checker
    wire is_alu0 = (op0 >= OP_MOVI && op0 <= OP_SHR);
    wire is_alu1 = (op1 >= OP_MOVI && op1 <= OP_SHR);

    wire op1_reads_ra = (op1 == OP_MOV)  || (op1 == OP_ADD)  || (op1 == OP_ADDI) ||
                        (op1 == OP_SUB)  || (op1 == OP_SUBI) || (op1 == OP_MUL)  ||
                        (op1 == OP_DIV)  || (op1 == OP_MOD)  || (op1 == OP_AND)  ||
                        (op1 == OP_OR)   || (op1 == OP_XOR)  || (op1 == OP_SHL)  ||
                        (op1 == OP_SHR)  || (op1 == OP_CMP)  || (op1 == OP_CMPI);

    wire op1_reads_rb = (op1 == OP_ADD)  || (op1 == OP_SUB)  || (op1 == OP_MUL)  ||
                        (op1 == OP_DIV)  || (op1 == OP_MOD)  || (op1 == OP_AND)  ||
                        (op1 == OP_OR)   || (op1 == OP_XOR)  || (op1 == OP_CMP);

    wire raw_hazard = (op1_reads_ra && (ra1 == rd0)) || (op1_reads_rb && (rb1 == rd0));
    wire waw_hazard = is_alu1 && (rd1 == rd0);

    // Can Dual-Issue when Pipe 0 is an ALU/MOV op and Pipe 1 is an independent ALU/MOV/CMP op!
    wire can_dual_issue = is_alu0 && (is_alu1 || op1 == OP_CMP || op1 == OP_CMPI) && !raw_hazard && !waw_hazard;

    // Parallel ALU 0 & ALU 1
    reg [3:0]  alu0_op, alu1_op;
    reg [31:0] alu0_b,  alu1_b;
    wire [31:0] alu0_res, alu1_res;

    always @(*) begin
        alu0_op = 4'd0; alu0_b = regs[rb0];
        case (op0)
            OP_ADD:  begin alu0_op = 4'd0; alu0_b = regs[rb0]; end
            OP_ADDI: begin alu0_op = 4'd0; alu0_b = imm0;      end
            OP_SUB:  begin alu0_op = 4'd1; alu0_b = regs[rb0]; end
            OP_SUBI: begin alu0_op = 4'd1; alu0_b = imm0;      end
            OP_MUL:  begin alu0_op = 4'd2; alu0_b = regs[rb0]; end
            OP_DIV:  begin alu0_op = 4'd3; alu0_b = regs[rb0]; end
            OP_MOD:  begin alu0_op = 4'd4; alu0_b = regs[rb0]; end
            OP_AND:  begin alu0_op = 4'd5; alu0_b = regs[rb0]; end
            OP_OR:   begin alu0_op = 4'd6; alu0_b = regs[rb0]; end
            OP_XOR:  begin alu0_op = 4'd7; alu0_b = regs[rb0]; end
            OP_SHL:  begin alu0_op = 4'd8; alu0_b = imm0;      end
            OP_SHR:  begin alu0_op = 4'd9; alu0_b = imm0;      end
            default: begin alu0_op = 4'd0; alu0_b = regs[rb0]; end
        endcase

        alu1_op = 4'd0; alu1_b = regs[rb1];
        case (op1)
            OP_ADD:  begin alu1_op = 4'd0; alu1_b = regs[rb1]; end
            OP_ADDI: begin alu1_op = 4'd0; alu1_b = imm1;      end
            OP_SUB:  begin alu1_op = 4'd1; alu1_b = regs[rb1]; end
            OP_SUBI: begin alu1_op = 4'd1; alu1_b = imm1;      end
            OP_MUL:  begin alu1_op = 4'd2; alu1_b = regs[rb1]; end
            OP_DIV:  begin alu1_op = 4'd3; alu1_b = regs[rb1]; end
            OP_MOD:  begin alu1_op = 4'd4; alu1_b = regs[rb1]; end
            OP_AND:  begin alu1_op = 4'd5; alu1_b = regs[rb1]; end
            OP_OR:   begin alu1_op = 4'd6; alu1_b = regs[rb1]; end
            OP_XOR:  begin alu1_op = 4'd7; alu1_b = regs[rb1]; end
            OP_SHL:  begin alu1_op = 4'd8; alu1_b = imm1;      end
            OP_SHR:  begin alu1_op = 4'd9; alu1_b = imm1;      end
            default: begin alu1_op = 4'd0; alu1_b = regs[rb1]; end
        endcase
    end

    alu32 u_alu0 (.a(regs[ra0]), .b(alu0_b), .alu_op(alu0_op), .result(alu0_res));
    alu32 u_alu1 (.a(regs[ra1]), .b(alu1_b), .alu_op(alu1_op), .result(alu1_res));

    // L1 Data Cache lookup for OP_LOAD
    wire [7:0] load_addr = regs[ra0][7:0];
    wire [4:0] l1_idx    = load_addr[4:0];
    wire [2:0] l1_tg     = load_addr[7:5];
    wire       l1_hit    = l1_valid[l1_idx] && (l1_tag[l1_idx] == l1_tg);

    wire [7:0] store_addr = regs[rb0][7:0];

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 8'd0; sp <= 8'd255;
            zf <= 1'b0; lt <= 1'b0; gt <= 1'b0;
            halted <= 1'b0;
            cycle_count <= 32'd0;
            retired_count <= 32'd0;
            dual_issue_count <= 32'd0;
            l1_hits <= 32'd0;
            l1_misses <= 32'd0;
            miss_timer <= 3'd0;
            for (i = 0; i < 8;  i = i + 1) regs[i]     <= 32'd0;
            for (i = 0; i < 32; i = i + 1) begin
                l1_valid[i] <= 1'b0;
                l1_tag[i]   <= 3'd0;
                l1_data[i]  <= 32'd0;
            end
        end else if (!halted) begin
            cycle_count <= cycle_count + 32'd1;

            // Handle L1 cache miss stall (4-cycle DRAM refill)
            if (miss_timer != 3'd0) begin
                miss_timer <= miss_timer - 3'd1;
                if (miss_timer == 3'd1) begin
                    // Refill L1 cache line and complete LOAD
                    l1_valid[l1_idx] <= 1'b1;
                    l1_tag[l1_idx]   <= l1_tg;
                    l1_data[l1_idx]  <= dmem[load_addr];
                    regs[rd0]        <= dmem[load_addr];
                    retired_count    <= retired_count + 32'd1;
                    pc               <= pc + 8'd1;
                end
            end else if (can_dual_issue) begin
                // ============ DUAL-ISSUE: EXECUTE 2 INSTRUCTIONS IN 1 CYCLE! ============
                dual_issue_count <= dual_issue_count + 32'd1;
                retired_count    <= retired_count + 32'd2;
                pc               <= pc + 8'd2;

                // Pipe 0 writeback
                if (op0 == OP_MOVI)      regs[rd0] <= imm0;
                else if (op0 == OP_MOV)  regs[rd0] <= regs[ra0];
                else                     regs[rd0] <= alu0_res;

                // Pipe 1 writeback / flags
                if (op1 == OP_MOVI)      regs[rd1] <= imm1;
                else if (op1 == OP_MOV)  regs[rd1] <= regs[ra1];
                else if (op1 == OP_CMP) begin
                    zf <= (regs[ra1] == regs[rb1]);
                    lt <= (regs[ra1] <  regs[rb1]);
                    gt <= (regs[ra1] >  regs[rb1]);
                end else if (op1 == OP_CMPI) begin
                    zf <= (regs[ra1] == imm1);
                    lt <= (regs[ra1] <  imm1);
                    gt <= (regs[ra1] >  imm1);
                end else begin
                    regs[rd1] <= alu1_res;
                end
            end else begin
                // ============ SINGLE-ISSUE EXECUTION ============
                case (op0)
                    OP_HALT: halted <= 1'b1;
                    OP_MOVI: begin regs[rd0] <= imm0;      retired_count <= retired_count + 32'd1; pc <= pc + 8'd1; end
                    OP_MOV:  begin regs[rd0] <= regs[ra0]; retired_count <= retired_count + 32'd1; pc <= pc + 8'd1; end
                    OP_ADD, OP_ADDI, OP_SUB, OP_SUBI, OP_MUL, OP_DIV, OP_MOD,
                    OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR: begin
                        regs[rd0] <= alu0_res;
                        retired_count <= retired_count + 32'd1;
                        pc <= pc + 8'd1;
                    end
                    OP_LOAD: begin
                        if (l1_hit) begin
                            regs[rd0]     <= l1_data[l1_idx];
                            l1_hits       <= l1_hits + 32'd1;
                            retired_count <= retired_count + 32'd1;
                            pc            <= pc + 8'd1;
                        end else begin
                            l1_misses  <= l1_misses + 32'd1;
                            miss_timer <= 3'd3; // 3 more cycles = 4 cycles total miss latency
                        end
                    end
                    OP_STORE: begin
                        // Write-through to both main RAM and L1 cache
                        dmem[store_addr] <= regs[ra0];
                        l1_valid[store_addr[4:0]] <= 1'b1;
                        l1_tag[store_addr[4:0]]   <= store_addr[7:5];
                        l1_data[store_addr[4:0]]  <= regs[ra0];
                        retired_count <= retired_count + 32'd1;
                        pc <= pc + 8'd1;
                    end
                    OP_CMP: begin
                        zf <= (regs[ra0] == regs[rb0]);
                        lt <= (regs[ra0] <  regs[rb0]);
                        gt <= (regs[ra0] >  regs[rb0]);
                        retired_count <= retired_count + 32'd1;
                        pc <= pc + 8'd1;
                    end
                    OP_CMPI: begin
                        zf <= (regs[ra0] == imm0);
                        lt <= (regs[ra0] <  imm0);
                        gt <= (regs[ra0] >  imm0);
                        retired_count <= retired_count + 32'd1;
                        pc <= pc + 8'd1;
                    end
                    OP_JMP:  begin retired_count <= retired_count + 32'd1; pc <= imm0[7:0]; end
                    OP_JZ:   begin retired_count <= retired_count + 32'd1; pc <= zf ? imm0[7:0] : (pc + 8'd1); end
                    OP_JNZ:  begin retired_count <= retired_count + 32'd1; pc <= (!zf) ? imm0[7:0] : (pc + 8'd1); end
                    OP_JGT:  begin retired_count <= retired_count + 32'd1; pc <= gt ? imm0[7:0] : (pc + 8'd1); end
                    OP_JLT:  begin retired_count <= retired_count + 32'd1; pc <= lt ? imm0[7:0] : (pc + 8'd1); end
                    OP_PUSH: begin
                        dmem[sp] <= regs[ra0];
                        sp <= sp - 8'd1;
                        retired_count <= retired_count + 32'd1;
                        pc <= pc + 8'd1;
                    end
                    OP_POP: begin
                        regs[rd0] <= dmem[sp + 8'd1];
                        sp <= sp + 8'd1;
                        retired_count <= retired_count + 32'd1;
                        pc <= pc + 8'd1;
                    end
                    OP_CALL: begin
                        dmem[sp] <= {24'd0, pc + 8'd1};
                        sp <= sp - 8'd1;
                        retired_count <= retired_count + 32'd1;
                        pc <= imm0[7:0];
                    end
                    OP_RET: begin
                        pc <= dmem[sp + 8'd1][7:0];
                        sp <= sp + 8'd1;
                        retired_count <= retired_count + 32'd1;
                    end
                    default: halted <= 1'b1;
                endcase
            end
        end
    end
endmodule

// 4-Core 2-Way Superscalar Processor (8 parallel 32-bit ALUs + 4x L1 Data Caches!)
module multicore_superscalar_l1 (
    input  wire        clk,
    input  wire        rst,
    output wire [3:0]  core_halted,
    output wire        all_halted,
    output reg  [31:0] wall_cycles,
    output wire [31:0] total_retired,
    output wire [31:0] total_dual_issues,
    output wire [31:0] total_l1_hits,
    output wire [31:0] total_l1_misses,
    output wire [31:0] c0_r0, c1_r0, c2_r0, c3_r0,
    output wire [31:0] reduced_sum_r0
);
    wire [31:0] cyc0, cyc1, cyc2, cyc3;
    wire [31:0] ret0, ret1, ret2, ret3;
    wire [31:0] di0, di1, di2, di3;
    wire [31:0] h0, h1, h2, h3;
    wire [31:0] m0, m1, m2, m3;
    wire [31:0] d0, d1, d2, d3;

    cpu32_superscalar_l1 core0 (.clk(clk), .rst(rst), .halted(core_halted[0]), .cycle_count(cyc0), .retired_count(ret0), .dual_issue_count(di0), .l1_hits(h0), .l1_misses(m0), .out_r0(c0_r0), .out_r1(d0));
    cpu32_superscalar_l1 core1 (.clk(clk), .rst(rst), .halted(core_halted[1]), .cycle_count(cyc1), .retired_count(ret1), .dual_issue_count(di1), .l1_hits(h1), .l1_misses(m1), .out_r0(c1_r0), .out_r1(d1));
    cpu32_superscalar_l1 core2 (.clk(clk), .rst(rst), .halted(core_halted[2]), .cycle_count(cyc2), .retired_count(ret2), .dual_issue_count(di2), .l1_hits(h2), .l1_misses(m2), .out_r0(c2_r0), .out_r1(d2));
    cpu32_superscalar_l1 core3 (.clk(clk), .rst(rst), .halted(core_halted[3]), .cycle_count(cyc3), .retired_count(ret3), .dual_issue_count(di3), .l1_hits(h3), .l1_misses(m3), .out_r0(c3_r0), .out_r1(d3));

    assign all_halted        = &core_halted;
    assign reduced_sum_r0    = c0_r0 + c1_r0 + c2_r0 + c3_r0;
    assign total_retired     = ret0 + ret1 + ret2 + ret3;
    assign total_dual_issues = di0 + di1 + di2 + di3;
    assign total_l1_hits     = h0 + h1 + h2 + h3;
    assign total_l1_misses   = m0 + m1 + m2 + m3;

    always @(posedge clk or posedge rst) begin
        if (rst) wall_cycles <= 32'd0;
        else if (!all_halted) wall_cycles <= wall_cycles + 32'd1;
    end
endmodule

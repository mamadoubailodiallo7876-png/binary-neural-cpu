// OS-Capable 32-bit RISC CPU with:
//   - Extended 4 KB IMEM (1024 x 32-bit) & 4 KB Physical RAM (1024 x 32-bit = 4 pages x 256 words)
//   - Hardware Stack Pointer (SP) + PUSH / POP / CALL / RET (real nested & recursive functions!)
//   - 2 Privilege Rings: RING 0 (KERNEL) & RING 1 (USER)
//   - Hardware MMU (4-entry Page Table: virtual->physical translation + User/Write/Valid permissions)
//   - Hardware SYSCALL / SYSRET & Page-Fault / Privilege-Violation Trap Controller!

module mmu_unit (
    input  wire        is_user_mode,
    input  wire        is_write,
    input  wire [9:0]  vaddr,
    // 4-entry Page Table (flattened for clean FPGA synthesis):
    // Each entry = {valid[0], user_ok[0], write_ok[0], phys_page[1:0]} = 5 bits -> 20 bits total
    input  wire [19:0] pt_flat,
    output wire [9:0]  paddr,
    output wire        fault
);
    wire [1:0] vpage = vaddr[9:8];
    wire [4:0] pte   = (vpage == 2'd0) ? pt_flat[ 4: 0] :
                       (vpage == 2'd1) ? pt_flat[ 9: 5] :
                       (vpage == 2'd2) ? pt_flat[14:10] :
                                         pt_flat[19:15];

    wire       pte_valid = pte[4];
    wire       pte_user  = pte[3];
    wire       pte_write = pte[2];
    wire [1:0] pte_ppn   = pte[1:0];

    assign paddr = {pte_ppn, vaddr[7:0]};
    // Hardware Memory Protection: Kernel (ring 0) bypasses user/write bits if valid;
    // User (ring 1) must satisfy valid && pte_user && (!is_write || pte_write)!
    assign fault = (!pte_valid) ||
                   (is_user_mode && !pte_user) ||
                   (is_user_mode && is_write && !pte_write);
endmodule


module cpu32_os_mmu (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg         user_mode,      // 0 = KERNEL (Ring 0), 1 = USER (Ring 1)
    output reg  [3:0]  trap_cause,     // 1=SYSCALL, 2=PAGE_FAULT, 3=PRIV_FAULT
    output reg  [9:0]  fault_vaddr,
    output reg  [31:0] total_cycles,
    output wire [31:0] r0_out,
    output wire [31:0] r1_out,
    output wire [31:0] sp_out,
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte
);
    // Opcodes
    localparam OP_HALT     = 5'd0;
    localparam OP_MOVI     = 5'd1;
    localparam OP_MOV      = 5'd2;
    localparam OP_ADD      = 5'd3;
    localparam OP_ADDI     = 5'd4;
    localparam OP_SUB      = 5'd5;
    localparam OP_MUL      = 5'd6;
    localparam OP_LOAD     = 5'd15;
    localparam OP_STORE    = 5'd16;
    localparam OP_CMPI     = 5'd18;
    localparam OP_JMP      = 5'd19;
    localparam OP_JZ       = 5'd20;
    localparam OP_JNZ      = 5'd21;
    localparam OP_PUSH     = 5'd24; // SP <= SP - 1; MEM[SP-1] <= regs[ra]
    localparam OP_POP      = 5'd25; // regs[rd] <= MEM[SP]; SP <= SP + 1
    localparam OP_CALL     = 5'd26; // PUSH(pc+1); pc <= imm[9:0]
    localparam OP_RET      = 5'd27; // POP -> pc
    localparam OP_SYSCALL  = 5'd28; // Trap to Kernel (cause=1)
    localparam OP_SYSRET   = 5'd29; // Kernel -> User mode at EPC (privileged!)
    localparam OP_MMU_MAP  = 5'd30; // Set PTE[ra[1:0]] <= imm[4:0] (privileged!)
    localparam OP_TRAP_SET = 5'd31; // Set trap_vec <= imm[9:0] or UART/EPC control (privileged!)

    // 4 KB IMEM (1024 words) & 4 KB Physical RAM (1024 words = 4 pages x 256 words)
    reg [31:0] imem [0:1023];
    reg [31:0] ram  [0:1023];
    reg [31:0] regs [0:7];
    reg [9:0]  pc;
    reg [9:0]  epc;
    reg [9:0]  trap_vec;
    reg [9:0]  sp;
    reg        zf;
    reg [19:0] pt_flat; // 4 x 5-bit PTEs

    assign r0_out = regs[0];
    assign r1_out = regs[1];
    assign sp_out = {22'd0, sp};

    // Decode
    wire [31:0] instr  = imem[pc];
    wire [4:0]  opcode = instr[31:27];
    wire [2:0]  rd     = instr[26:24];
    wire [2:0]  ra     = instr[23:21];
    wire [2:0]  rb     = instr[20:18];
    wire [31:0] imm    = {14'd0, instr[17:0]};

    // Determine effective virtual address & write intent for MMU check
    wire is_mem_op = (opcode == OP_LOAD) || (opcode == OP_STORE) ||
                     (opcode == OP_PUSH) || (opcode == OP_POP)   ||
                     (opcode == OP_CALL) || (opcode == OP_RET);
    wire is_write  = (opcode == OP_STORE) || (opcode == OP_PUSH) || (opcode == OP_CALL);
    wire [9:0] eff_vaddr = (opcode == OP_LOAD)  ? regs[ra][9:0] :
                           (opcode == OP_STORE) ? regs[rb][9:0] :
                           (opcode == OP_PUSH || opcode == OP_CALL) ? (sp - 10'd1) :
                                                                      sp;

    wire [9:0] mmu_paddr;
    wire       mmu_fault;

    mmu_unit u_mmu (
        .is_user_mode(user_mode),
        .is_write(is_write),
        .vaddr(eff_vaddr),
        .pt_flat(pt_flat),
        .paddr(mmu_paddr),
        .fault(mmu_fault)
    );

    reg [15:0] timer_period;
    reg [15:0] timer_cnt;

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 10'd0; epc <= 10'd0; trap_vec <= 10'd0; sp <= 10'd255;
            user_mode <= 1'b0; // Boot in RING 0 (KERNEL)
            trap_cause <= 4'd0; fault_vaddr <= 10'd0;
            timer_period <= 16'd0; timer_cnt <= 16'd0;
            zf <= 1'b0; halted <= 1'b0; total_cycles <= 32'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            // Default identity-mapped Kernel page table (valid=1, user=0, write=1)
            pt_flat <= {5'b10111, 5'b10110, 5'b10101, 5'b10100};
            for (i = 0; i < 8; i = i + 1) regs[i] <= 32'd0;
        end else if (!halted) begin
            total_cycles  <= total_cycles + 32'd1;
            uart_tx_valid <= 1'b0;

            // ---- Preemptive Hardware Timer IRQ (preempts User Mode Ring 1 -> Kernel Ring 0!) ----
            if (user_mode && timer_period != 16'd0 && (timer_cnt + 16'd1 >= timer_period)) begin
                timer_cnt  <= 16'd0;
                epc        <= pc;
                trap_cause <= 4'd4; // TIMER_PREEMPT_IRQ!
                user_mode  <= 1'b0; // Escalate to KERNEL Scheduler
                pc         <= trap_vec;
            end else if (is_mem_op && mmu_fault) begin
                // ---- Hardware MMU Page-Fault Check ----
                epc         <= pc;
                fault_vaddr <= eff_vaddr;
                trap_cause  <= 4'd2; // PAGE_FAULT!
                user_mode   <= 1'b0; // Escalate to KERNEL
                pc          <= trap_vec;
            end else begin
                if (user_mode && timer_period != 16'd0)
                    timer_cnt <= timer_cnt + 16'd1;

                case (opcode)
                    OP_HALT: begin
                        if (user_mode) begin
                            epc <= pc; trap_cause <= 4'd3; user_mode <= 1'b0; pc <= trap_vec;
                        end else begin
                            halted <= 1'b1;
                        end
                    end
                    OP_MOVI: begin regs[rd] <= imm; pc <= pc + 10'd1; end
                    OP_MOV:  begin regs[rd] <= regs[ra]; pc <= pc + 10'd1; end
                    OP_ADD:  begin regs[rd] <= regs[ra] + regs[rb]; pc <= pc + 10'd1; end
                    OP_ADDI: begin regs[rd] <= regs[ra] + imm; pc <= pc + 10'd1; end
                    OP_SUB:  begin regs[rd] <= regs[ra] - regs[rb]; pc <= pc + 10'd1; end
                    OP_MUL:  begin regs[rd] <= regs[ra] * regs[rb]; pc <= pc + 10'd1; end
                    OP_CMPI: begin zf <= (regs[ra] == imm); pc <= pc + 10'd1; end
                    OP_JMP:  begin pc <= imm[9:0]; end
                    OP_JZ:   begin pc <= zf ? imm[9:0] : (pc + 10'd1); end
                    OP_JNZ:  begin pc <= (!zf) ? imm[9:0] : (pc + 10'd1); end

                    // ---- MMU-Translated Memory & Hardware Stack ----
                    OP_LOAD: begin
                        regs[rd] <= ram[mmu_paddr];
                        pc <= pc + 10'd1;
                    end
                    OP_STORE: begin
                        ram[mmu_paddr] <= regs[ra];
                        pc <= pc + 10'd1;
                    end
                    OP_PUSH: begin
                        ram[mmu_paddr] <= regs[ra];
                        sp <= sp - 10'd1;
                        pc <= pc + 10'd1;
                    end
                    OP_POP: begin
                        regs[rd] <= ram[mmu_paddr];
                        sp <= sp + 10'd1;
                        pc <= pc + 10'd1;
                    end
                    OP_CALL: begin
                        ram[mmu_paddr] <= {22'd0, pc + 10'd1};
                        sp <= sp - 10'd1;
                        pc <= imm[9:0];
                    end
                    OP_RET: begin
                        pc <= ram[mmu_paddr][9:0];
                        sp <= sp + 10'd1;
                    end

                    // ---- Syscall & Privileged Kernel Instructions ----
                    OP_SYSCALL: begin
                        epc        <= pc + 10'd1;
                        trap_cause <= 4'd1; // SYSCALL
                        user_mode  <= 1'b0; // Enter KERNEL (Ring 0)
                        pc         <= trap_vec;
                    end
                    OP_SYSRET: begin
                        if (user_mode) begin
                            epc <= pc; trap_cause <= 4'd3; user_mode <= 1'b0; pc <= trap_vec;
                        end else begin
                            user_mode <= 1'b1; // Drop to USER (Ring 1)
                            pc        <= epc;
                        end
                    end
                    OP_MMU_MAP: begin
                        if (user_mode) begin
                            epc <= pc; trap_cause <= 4'd3; user_mode <= 1'b0; pc <= trap_vec;
                        end else begin
                            case (ra[1:0])
                                2'd0: pt_flat[ 4: 0] <= imm[4:0];
                                2'd1: pt_flat[ 9: 5] <= imm[4:0];
                                2'd2: pt_flat[14:10] <= imm[4:0];
                                2'd3: pt_flat[19:15] <= imm[4:0];
                            endcase
                            pc <= pc + 10'd1;
                        end
                    end
                    OP_TRAP_SET: begin
                        // Sub-ops via rd (Kernel only!):
                        //   rd=0: trap_vec     <= imm[9:0]
                        //   rd=1: epc          <= imm[9:0]
                        //   rd=2: sp           <= imm[9:0]
                        //   rd=3: UART TX      <= regs[ra][7:0]
                        //   rd=4: regs[ra]     <= {28'd0, trap_cause}
                        //   rd=5: timer_period <= imm[15:0]; timer_cnt <= 0
                        //   rd=6: regs[ra]     <= {22'd0, epc}
                        //   rd=7: epc          <= regs[ra][9:0]
                        if (user_mode) begin
                            epc <= pc; trap_cause <= 4'd3; user_mode <= 1'b0; pc <= trap_vec;
                        end else begin
                            case (rd)
                                3'd0: trap_vec <= imm[9:0];
                                3'd1: epc      <= imm[9:0];
                                3'd2: sp       <= imm[9:0];
                                3'd3: begin uart_tx_valid <= 1'b1; uart_tx_byte <= regs[ra][7:0]; end
                                3'd4: regs[ra] <= {28'd0, trap_cause};
                                3'd5: begin timer_period <= imm[15:0]; timer_cnt <= 16'd0; end
                                3'd6: regs[ra] <= {22'd0, epc};
                                3'd7: epc      <= regs[ra][9:0];
                            endcase
                            pc <= pc + 10'd1;
                        end
                    end
                    default: pc <= pc + 10'd1;
                endcase
            end
        end
    end
endmodule

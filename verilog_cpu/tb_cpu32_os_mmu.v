`timescale 1ns/1ps
// Testbench: OS-Capable 32-bit CPU with Hardware MMU, Kernel/User Rings, Recursive CALL/RET, SYSCALL & Page Fault Trap!
module tb_cpu32_os_mmu;
    reg clk = 0, rst = 1;
    wire halted, user_mode, uart_tx_valid;
    wire [3:0]  trap_cause;
    wire [9:0]  fault_vaddr;
    wire [31:0] total_cycles, r0_out, r1_out, sp_out;
    wire [7:0]  uart_tx_byte;

    always #1.43 clk = ~clk; // 350 MHz

    cpu32_os_mmu dut (
        .clk(clk), .rst(rst), .halted(halted), .user_mode(user_mode),
        .trap_cause(trap_cause), .fault_vaddr(fault_vaddr),
        .total_cycles(total_cycles), .r0_out(r0_out), .r1_out(r1_out), .sp_out(sp_out),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte)
    );

    function [31:0] enc;
        input [4:0]  op;
        input [2:0]  rd, ra, rb;
        input [17:0] imm;
        begin
            enc = {op, rd, ra, rb, imm};
        end
    endfunction

    localparam OP_HALT=5'd0, OP_MOVI=5'd1, OP_MOV=5'd2, OP_ADD=5'd3, OP_ADDI=5'd4,
               OP_SUB=5'd5, OP_MUL=5'd6, OP_LOAD=5'd15, OP_STORE=5'd16, OP_CMPI=5'd18,
               OP_JMP=5'd19, OP_JZ=5'd20, OP_JNZ=5'd21, OP_PUSH=5'd24, OP_POP=5'd25,
               OP_CALL=5'd26, OP_RET=5'd27, OP_SYSCALL=5'd28, OP_SYSRET=5'd29,
               OP_MMU_MAP=5'd30, OP_TRAP_SET=5'd31;

    integer i, syscall_uart_ok, trap_uart_ok;
    reg [7:0] uart_buf [0:31];
    integer   uart_cnt;

    always @(posedge clk) begin
        if (uart_tx_valid) begin
            uart_buf[uart_cnt] = uart_tx_byte;
            uart_cnt = uart_cnt + 1;
            $write("%c", uart_tx_byte);
        end
    end

    initial begin
        uart_cnt = 0;
        for (i = 0; i < 1024; i = i + 1) begin
            dut.imem[i] = 32'd0;
            dut.ram[i]  = 32'd0;
        end

        // Put a Kernel-only secret at Physical Page 3 (0x300 = 768)
        dut.ram[10'h300] = 32'hDEADBEEF;

        // ============================================================
        // 1. KERNEL BOOT (RING 0, PC = 0..7)
        // ============================================================
        // Map VPage 0 -> PPage 2 (valid=1, user=1, write=1 -> 5'b11110) : User RAM + Stack!
        dut.imem[0] = enc(OP_MMU_MAP,  3'd0, 3'd0, 3'd0, 18'b11110);
        // Map VPage 3 -> PPage 3 (valid=1, user=0, write=1 -> 5'b10111) : Kernel-Only Secret!
        dut.imem[1] = enc(OP_MMU_MAP,  3'd0, 3'd3, 3'd0, 18'b10111);
        // Set OS Trap Handler at PC = 80
        dut.imem[2] = enc(OP_TRAP_SET, 3'd0, 3'd0, 3'd0, 18'd80);
        // Set User Stack SP = 200 (virtual addr 200 -> translated by MMU to physical 0x200 + 200!)
        dut.imem[3] = enc(OP_TRAP_SET, 3'd2, 3'd0, 3'd0, 18'd200);
        // Set User Entry EPC = 20 and drop to RING 1 (USER MODE) via SYSRET!
        dut.imem[4] = enc(OP_TRAP_SET, 3'd1, 3'd0, 3'd0, 18'd20);
        dut.imem[5] = enc(OP_SYSRET,   3'd0, 3'd0, 3'd0, 18'd0);

        // ============================================================
        // 2. USER-SPACE PROCESS (RING 1, PC = 20..30)
        // ============================================================
        // Compute recursive fact(6) = 720 using hardware CALL/PUSH/POP/RET on MMU-translated stack!
        dut.imem[20] = enc(OP_MOVI,    3'd0, 3'd0, 3'd0, 18'd6);     // R0 = 6
        dut.imem[21] = enc(OP_CALL,    3'd0, 3'd0, 3'd0, 18'd40);    // R1 = fact(6) = 720
        // Store result 720 at Virtual Addr 10 -> MMU maps to Physical Addr 0x20A (522)!
        dut.imem[22] = enc(OP_MOVI,    3'd2, 3'd0, 3'd0, 18'd10);
        dut.imem[23] = enc(OP_STORE,   3'd0, 3'd1, 3'd2, 18'd0);
        // Execute SYSCALL to ask Kernel to print 'K' over UART!
        dut.imem[24] = enc(OP_MOVI,    3'd3, 3'd0, 3'd0, 18'd75);    // 'K'
        dut.imem[25] = enc(OP_SYSCALL, 3'd0, 3'd0, 3'd0, 18'd0);
        // SECURITY ATTACK: User tries to read Kernel-Only Secret at VAddr 0x300! -> MMU PAGE FAULT!
        dut.imem[26] = enc(OP_MOVI,    3'd4, 3'd0, 3'd0, 18'h300);
        dut.imem[27] = enc(OP_LOAD,    3'd5, 3'd4, 3'd0, 18'd0);     // MUST TRAP!
        dut.imem[28] = enc(OP_HALT,    3'd0, 3'd0, 3'd0, 18'd0);

        // ============================================================
        // 3. RECURSIVE FUNCTION fact(R0) -> R1 (PC = 40..52, runs in RING 1!)
        // ============================================================
        dut.imem[40] = enc(OP_CMPI,    3'd0, 3'd0, 3'd0, 18'd1);
        dut.imem[41] = enc(OP_JNZ,     3'd0, 3'd0, 3'd0, 18'd44);
        dut.imem[42] = enc(OP_MOVI,    3'd1, 3'd0, 3'd0, 18'd1);     // Base case: return 1
        dut.imem[43] = enc(OP_RET,     3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[44] = enc(OP_PUSH,    3'd0, 3'd0, 3'd0, 18'd0);     // Save n on virtual stack
        dut.imem[45] = enc(OP_MOVI,    3'd6, 3'd0, 3'd0, 18'd1);
        dut.imem[46] = enc(OP_SUB,     3'd0, 3'd0, 3'd6, 18'd0);     // R0 = n - 1
        dut.imem[47] = enc(OP_CALL,    3'd0, 3'd0, 3'd0, 18'd40);    // Recursive call!
        dut.imem[48] = enc(OP_POP,     3'd0, 3'd0, 3'd0, 18'd0);     // Restore n
        dut.imem[49] = enc(OP_MUL,     3'd1, 3'd1, 3'd0, 18'd0);     // R1 = fact(n-1) * n
        dut.imem[50] = enc(OP_RET,     3'd0, 3'd0, 3'd0, 18'd0);

        // ============================================================
        // 4. OS KERNEL TRAP HANDLER (RING 0, PC = 80..92)
        // ============================================================
        dut.imem[80] = enc(OP_TRAP_SET, 3'd4, 3'd7, 3'd0, 18'd0);    // R7 = trap_cause
        dut.imem[81] = enc(OP_CMPI,     3'd0, 3'd7, 3'd0, 18'd1);    // Is it SYSCALL (1)?
        dut.imem[82] = enc(OP_JNZ,      3'd0, 3'd0, 3'd0, 18'd85);
        // Handle SYSCALL: print char in R3 via privileged UART, then SYSRET back to User!
        dut.imem[83] = enc(OP_TRAP_SET, 3'd3, 3'd3, 3'd0, 18'd0);
        dut.imem[84] = enc(OP_SYSRET,   3'd0, 3'd0, 3'd0, 18'd0);
        // Handle PAGE_FAULT (2): print '!' and cleanly HALT in Kernel Mode!
        dut.imem[85] = enc(OP_MOVI,     3'd6, 3'd0, 3'd0, 18'd33);   // '!'
        dut.imem[86] = enc(OP_TRAP_SET, 3'd3, 3'd6, 3'd0, 18'd0);
        dut.imem[87] = enc(OP_HALT,     3'd0, 3'd0, 3'd0, 18'd0);

        $display("=== TEST CPU 32-BIT OS-GRADE (MMU + RING 0/1 + PILE CALL/RET + SYSCALL + PAGE FAULT) ===");
        $write("  [KERNEL UART] ");
        #4; rst = 0;
        wait(halted == 1'b1);
        #5;
        $write("\n");

        $display("  1. Récursion fact(6) en User Mode (CALL/PUSH/POP/RET) : R1 = %0d (attendu 720)", r1_out);
        $display("  2. Traduction MMU (VAddr 0x00A -> PAddr 0x20A)        : RAM[0x20A] = %0d (attendu 720)", dut.ram[10'h20A]);
        $display("  3. Isolation Mémoire (Attaque User sur 0x300)         : Trap=%0d (PAGE_FAULT=2), VAddr=0x%03X, R5=0x%08X (secret bloqué!)",
                 trap_cause, fault_vaddr, dut.regs[5]);
        $display("  4. Cycles totaux (Boot+MMU+fact(6)+Syscall+Trap)      : %0d cycles | Ring final=%0d (KERNEL=0)",
                 total_cycles, user_mode);
        $display("=== VERDICT CPU 32-BIT OS-GRADE + MMU + PILE : %s ===",
                 (r1_out == 720 && dut.ram[10'h20A] == 720 && trap_cause == 4'd2 &&
                  fault_vaddr == 10'h300 && dut.regs[5] == 32'd0 && user_mode == 1'b0 &&
                  uart_cnt == 2 && uart_buf[0] == "K" && uart_buf[1] == "!") ? "PASS" : "FAIL");
        $finish;
    end
endmodule

`timescale 1ns/1ps
// Testbench: Preemptive Multitasking Mini-OS running 2 Isolated User Processes (Process A & Process B)!
// Demonstrates:
//   - Hardware Timer Preemption (every 10 user cycles -> Kernel Scheduler)
//   - Full Context Switch (saving/restoring PC & R0 in Kernel Process Control Blocks)
//   - Dynamic MMU Page Table Switching (BOTH processes write to VAddr 0x000, isolated into PPage 1 vs PPage 2!)
//   - Interleaved SYSCALL UART output ("A", "B", "A", "B", ...) and clean Kernel shutdown after 6 switches!
module tb_mini_os_multitask;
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
               OP_LOAD=5'd15, OP_STORE=5'd16, OP_CMPI=5'd18, OP_JMP=5'd19, OP_JZ=5'd20,
               OP_JNZ=5'd21, OP_SYSCALL=5'd28, OP_SYSRET=5'd29, OP_MMU_MAP=5'd30, OP_TRAP_SET=5'd31;

    integer i, a_cnt, b_cnt, uart_cnt;
    reg [7:0] uart_buf [0:31];

    always @(posedge clk) begin
        if (uart_tx_valid) begin
            uart_buf[uart_cnt] = uart_tx_byte;
            uart_cnt = uart_cnt + 1;
            if (uart_tx_byte == "A") a_cnt = a_cnt + 1;
            if (uart_tx_byte == "B") b_cnt = b_cnt + 1;
            $write("%c", uart_tx_byte);
        end
    end

    initial begin
        uart_cnt = 0; a_cnt = 0; b_cnt = 0;
        for (i = 0; i < 1024; i = i + 1) begin
            dut.imem[i] = 32'd0;
            dut.ram[i]  = 32'd0;
        end

        // Kernel PCB layout in Physical Page 3 (Kernel-only VAddr 0x300..0x30F):
        //   0x300 = current_pid (0 = Proc A, 1 = Proc B)
        //   0x301 = switch_count (halt after 6 preemptive context switches)
        //   0x302 = PCB_A.pc (init 30),  0x303 = PCB_A.r0 (init 0)
        //   0x304 = PCB_B.pc (init 50),  0x305 = PCB_B.r0 (init 0)
        dut.ram[10'h300] = 32'd0;  // Start with Process A
        dut.ram[10'h301] = 32'd0;  // Context switch counter
        dut.ram[10'h302] = 32'd30; // Process A entry PC = 30
        dut.ram[10'h303] = 32'd0;  // Process A initial R0 = 0
        dut.ram[10'h304] = 32'd50; // Process B entry PC = 50
        dut.ram[10'h305] = 32'd0;  // Process B initial R0 = 0

        // ============================================================
        // 1. KERNEL BOOT (PC = 0..7, RING 0)
        // ============================================================
        // Map VPage 0 -> PPage 1 (User RW) for Process A!
        dut.imem[0] = enc(OP_MMU_MAP,  3'd0, 3'd0, 3'd0, 18'b11101);
        // Set OS Scheduler / Trap Handler at PC = 100
        dut.imem[1] = enc(OP_TRAP_SET, 3'd0, 3'd0, 3'd0, 18'd100);
        // Arm Hardware Preemption Timer: preempt User Mode every 10 cycles!
        dut.imem[2] = enc(OP_TRAP_SET, 3'd5, 3'd0, 3'd0, 18'd10);
        // Launch Process A (EPC = 30) in RING 1 (USER MODE)!
        dut.imem[3] = enc(OP_TRAP_SET, 3'd1, 3'd0, 3'd0, 18'd30);
        dut.imem[4] = enc(OP_MOVI,     3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[5] = enc(OP_SYSRET,   3'd0, 3'd0, 3'd0, 18'd0);

        // ============================================================
        // 2. PROCESS A (PC = 30..36, RING 1, VPage 0 -> Physical Page 1)
        // ============================================================
        // Increments private counter R0, stores to VAddr 0x000 (PAddr 0x100!), SYSCALL 'A'
        dut.imem[30] = enc(OP_ADDI,    3'd0, 3'd0, 3'd0, 18'd1);     // R0++
        dut.imem[31] = enc(OP_MOVI,    3'd1, 3'd0, 3'd0, 18'd0);     // VAddr = 0x000
        dut.imem[32] = enc(OP_STORE,   3'd0, 3'd0, 3'd1, 18'd0);     // RAM[0x100] = R0
        dut.imem[33] = enc(OP_MOVI,    3'd3, 3'd0, 3'd0, 18'd65);    // 'A'
        dut.imem[34] = enc(OP_SYSCALL, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[35] = enc(OP_JMP,     3'd0, 3'd0, 3'd0, 18'd30);    // Loop forever (preempted by timer!)

        // ============================================================
        // 3. PROCESS B (PC = 50..56, RING 1, VPage 0 -> Physical Page 2)
        // ============================================================
        // Increments private counter R0 by +10, stores to SAME VAddr 0x000 (PAddr 0x200!), SYSCALL 'B'
        dut.imem[50] = enc(OP_ADDI,    3'd0, 3'd0, 3'd0, 18'd10);    // R0 += 10
        dut.imem[51] = enc(OP_MOVI,    3'd1, 3'd0, 3'd0, 18'd0);     // SAME VAddr = 0x000!
        dut.imem[52] = enc(OP_STORE,   3'd0, 3'd0, 3'd1, 18'd0);     // RAM[0x200] = R0 (isolated!)
        dut.imem[53] = enc(OP_MOVI,    3'd3, 3'd0, 3'd0, 18'd66);    // 'B'
        dut.imem[54] = enc(OP_SYSCALL, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[55] = enc(OP_JMP,     3'd0, 3'd0, 3'd0, 18'd50);    // Loop forever (preempted by timer!)

        // ============================================================
        // 4. PREEMPTIVE OS SCHEDULER & SYSCALL HANDLER (PC = 100..145, RING 0)
        // ============================================================
        // R7 = trap_cause (1 = SYSCALL, 4 = TIMER_PREEMPT)
        dut.imem[100] = enc(OP_TRAP_SET, 3'd4, 3'd7, 3'd0, 18'd0);
        dut.imem[101] = enc(OP_CMPI,     3'd0, 3'd7, 3'd0, 18'd1);
        dut.imem[102] = enc(OP_JNZ,      3'd0, 3'd0, 3'd0, 18'd106);
        // ---- SYSCALL: print char in R3 via privileged UART, return to same process ----
        dut.imem[103] = enc(OP_TRAP_SET, 3'd3, 3'd3, 3'd0, 18'd0);
        dut.imem[104] = enc(OP_SYSRET,   3'd0, 3'd0, 3'd0, 18'd0);

        // ---- TIMER PREEMPTION: Context Switch A <-> B ----
        // Increment switch_count (RAM[0x301]); if == 6 -> HALT cleanly!
        dut.imem[106] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h301);
        dut.imem[107] = enc(OP_LOAD,     3'd6, 3'd5, 3'd0, 18'd0);
        dut.imem[108] = enc(OP_ADDI,     3'd6, 3'd6, 3'd0, 18'd1);
        dut.imem[109] = enc(OP_STORE,    3'd0, 3'd6, 3'd5, 18'd0);
        dut.imem[110] = enc(OP_CMPI,     3'd0, 3'd6, 3'd0, 18'd6);
        dut.imem[111] = enc(OP_JNZ,      3'd0, 3'd0, 3'd0, 18'd113);
        dut.imem[112] = enc(OP_HALT,     3'd0, 3'd0, 3'd0, 18'd0);

        // Read current_pid (RAM[0x300]) -> R6; Save interrupted EPC -> R4
        dut.imem[113] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h300);
        dut.imem[114] = enc(OP_LOAD,     3'd6, 3'd5, 3'd0, 18'd0);
        dut.imem[115] = enc(OP_TRAP_SET, 3'd6, 3'd4, 3'd0, 18'd0);   // R4 = interrupted EPC
        dut.imem[116] = enc(OP_CMPI,     3'd0, 3'd6, 3'd0, 18'd0);
        dut.imem[117] = enc(OP_JNZ,      3'd0, 3'd0, 3'd0, 18'd130); // If PID==1, switch B -> A

        // ---- Switch A (PID 0) -> B (PID 1) ----
        dut.imem[118] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h302);
        dut.imem[119] = enc(OP_STORE,    3'd0, 3'd4, 3'd5, 18'd0);   // Save PCB_A.pc
        dut.imem[120] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h303);
        dut.imem[121] = enc(OP_STORE,    3'd0, 3'd0, 3'd5, 18'd0);   // Save PCB_A.r0
        dut.imem[122] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h300);
        dut.imem[123] = enc(OP_MOVI,     3'd6, 3'd0, 3'd0, 18'd1);
        dut.imem[124] = enc(OP_STORE,    3'd0, 3'd6, 3'd5, 18'd0);   // current_pid = 1 (B)
        dut.imem[125] = enc(OP_MMU_MAP,  3'd0, 3'd0, 3'd0, 18'b11110); // MMU: VPage 0 -> PPage 2 (B)!
        dut.imem[126] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h304);
        dut.imem[127] = enc(OP_LOAD,     3'd4, 3'd5, 3'd0, 18'd0);   // Restore PCB_B.pc
        dut.imem[128] = enc(OP_TRAP_SET, 3'd7, 3'd4, 3'd0, 18'd0);   // EPC = PCB_B.pc
        dut.imem[129] = enc(OP_JMP,      3'd0, 3'd0, 3'd0, 18'd142);

        // ---- Switch B (PID 1) -> A (PID 0) ----
        dut.imem[130] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h304);
        dut.imem[131] = enc(OP_STORE,    3'd0, 3'd4, 3'd5, 18'd0);   // Save PCB_B.pc
        dut.imem[132] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h305);
        dut.imem[133] = enc(OP_STORE,    3'd0, 3'd0, 3'd5, 18'd0);   // Save PCB_B.r0
        dut.imem[134] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h300);
        dut.imem[135] = enc(OP_MOVI,     3'd6, 3'd0, 3'd0, 18'd0);
        dut.imem[136] = enc(OP_STORE,    3'd0, 3'd6, 3'd5, 18'd0);   // current_pid = 0 (A)
        dut.imem[137] = enc(OP_MMU_MAP,  3'd0, 3'd0, 3'd0, 18'b11101); // MMU: VPage 0 -> PPage 1 (A)!
        dut.imem[138] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h302);
        dut.imem[139] = enc(OP_LOAD,     3'd4, 3'd5, 3'd0, 18'd0);   // Restore PCB_A.pc
        dut.imem[140] = enc(OP_TRAP_SET, 3'd7, 3'd4, 3'd0, 18'd0);   // EPC = PCB_A.pc
        dut.imem[141] = enc(OP_JMP,      3'd0, 3'd0, 3'd0, 18'd145);

        // Restore R0 for B (142..144) or A (145..147) and SYSRET!
        dut.imem[142] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h305);
        dut.imem[143] = enc(OP_LOAD,     3'd0, 3'd5, 3'd0, 18'd0);
        dut.imem[144] = enc(OP_SYSRET,   3'd0, 3'd0, 3'd0, 18'd0);

        dut.imem[145] = enc(OP_MOVI,     3'd5, 3'd0, 3'd0, 18'h303);
        dut.imem[146] = enc(OP_LOAD,     3'd0, 3'd5, 3'd0, 18'd0);
        dut.imem[147] = enc(OP_SYSRET,   3'd0, 3'd0, 3'd0, 18'd0);

        $display("=== TEST MINI-OS MULTITÂCHE PRÉEMPTIF (2 PROCESSUS ISOLÉS PAR MMU + TIMER IRQ) ===");
        $write("  [OS UART ENTRELACÉ] ");
        #4; rst = 0;
        wait(halted == 1'b1);
        #5;
        $write("\n");

        $display("  Changements de contexte préemptifs (Timer IRQ) : %0d", dut.ram[10'h301]);
        $display("  Mémoire isolée Process A (VAddr 0x000 -> PAddr 0x100) : compteur = %0d (émissions 'A' = %0d)",
                 dut.ram[10'h100], a_cnt);
        $display("  Mémoire isolée Process B (VAddr 0x000 -> PAddr 0x200) : compteur = %0d (émissions 'B' = %0d)",
                 dut.ram[10'h200], b_cnt);
        $display("  Cycles totaux (Boot + 2 processus + 6 context switches) : %0d cycles", total_cycles);
        $display("=== VERDICT MINI-OS MULTITÂCHE PRÉEMPTIF : %s ===",
                 (dut.ram[10'h301] == 32'd6 && dut.ram[10'h100] >= 32'd3 &&
                  dut.ram[10'h200] >= 32'd30 && a_cnt >= 3 && b_cnt >= 3) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

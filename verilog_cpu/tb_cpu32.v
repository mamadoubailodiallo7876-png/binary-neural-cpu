`timescale 1ns/1ps
// Hardware Testbench for cpu32: runs 4 real 32-bit machine-code programs at 100 MHz simulated clock
module tb_cpu32;
    reg clk = 0;
    reg rst = 1;
    wire halted;
    wire [31:0] cycle_count;
    wire [31:0] out_r0;
    wire [31:0] out_r1;

    // 100 MHz clock (10 ns period)
    always #5 clk = ~clk;

    cpu32 dut (
        .clk         (clk),
        .rst         (rst),
        .halted      (halted),
        .cycle_count (cycle_count),
        .out_r0      (out_r0),
        .out_r1      (out_r1)
    );

    // Helper function to pack 32-bit machine instruction
    function [31:0] enc;
        input [4:0]  op;
        input [2:0]  rd;
        input [2:0]  ra;
        input [2:0]  rb;
        input [17:0] imm;
        begin
            enc = {op, rd, ra, rb, imm};
        end
    endfunction

    localparam OP_HALT=5'd0, OP_MOVI=5'd1, OP_MOV=5'd2, OP_ADD=5'd3, OP_ADDI=5'd4,
               OP_SUB=5'd5, OP_SUBI=5'd6, OP_MUL=5'd7, OP_DIV=5'd8, OP_MOD=5'd9,
               OP_LOAD=5'd15, OP_STORE=5'd16, OP_CMP=5'd17, OP_CMPI=5'd18,
               OP_JMP=5'd19, OP_JZ=5'd20, OP_JNZ=5'd21, OP_JGT=5'd22,
               OP_PUSH=5'd24, OP_POP=5'd25, OP_CALL=5'd26, OP_RET=5'd27;

    integer k;
    task clear_mem;
        begin
            for (k = 0; k < 256; k = k + 1) begin
                dut.imem[k] = 32'd0;
                dut.dmem[k] = 32'd0;
            end
        end
    endtask

    task run_until_halt;
        begin
            rst = 1;
            #12;
            rst = 0;
            wait (halted == 1'b1);
            #10;
        end
    endtask

    integer pass_count = 0;

    initial begin
        $dumpfile("cpu32.vcd");
        $dumpvars(0, tb_cpu32);

        $display("=== SIMULATION MATÉRIELLE VERILOG DU CPU 32 BITS (Horloge 100 MHz) ===\n");

        // -----------------------------------------------------------------
        // TEST 1: Fibonacci F(20) = 6765
        // -----------------------------------------------------------------
        clear_mem();
        dut.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);    // R0 = 0 (a)
        dut.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);    // R1 = 1 (b)
        dut.imem[2] = enc(OP_MOVI, 3'd2, 3'd0, 3'd0, 18'd20);   // R2 = 20 (n)
        dut.imem[3] = enc(OP_CMPI, 3'd0, 3'd2, 3'd0, 18'd0);    // CMP R2, 0
        dut.imem[4] = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd10);   // JZ done
        dut.imem[5] = enc(OP_ADD,  3'd3, 3'd0, 3'd1, 18'd0);    // R3 = R0 + R1
        dut.imem[6] = enc(OP_MOV,  3'd0, 3'd1, 3'd0, 18'd0);    // R0 = R1
        dut.imem[7] = enc(OP_MOV,  3'd1, 3'd3, 3'd0, 18'd0);    // R1 = R3
        dut.imem[8] = enc(OP_SUBI, 3'd2, 3'd2, 3'd0, 18'd1);    // R2 -= 1
        dut.imem[9] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd3);    // JMP loop
        dut.imem[10]= enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[1] Fibonacci F(20)            : R0 = %0d (attendu 6765)    [%s] | %0d cycles (%0d ns à 100 MHz)",
                 out_r0, (out_r0 == 32'd6765) ? "OK" : "ERREUR", cycle_count, cycle_count * 10);
        if (out_r0 == 32'd6765) pass_count = pass_count + 1;

        // -----------------------------------------------------------------
        // TEST 2: Recursive Factorial 10! = 3,628,800 (CALL/RET/PUSH/POP)
        // -----------------------------------------------------------------
        clear_mem();
        dut.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd10);  // R0 = 10
        dut.imem[1]  = enc(OP_CALL, 3'd0, 3'd0, 3'd0, 18'd3);   // CALL fact
        dut.imem[2]  = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        // fact (addr 3):
        dut.imem[3]  = enc(OP_CMPI, 3'd0, 3'd0, 3'd0, 18'd1);   // CMP R0, 1
        dut.imem[4]  = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd7);   // JGT recurse
        dut.imem[5]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);   // R1 = 1
        dut.imem[6]  = enc(OP_RET,  3'd0, 3'd0, 3'd0, 18'd0);
        // recurse (addr 7):
        dut.imem[7]  = enc(OP_PUSH, 3'd0, 3'd0, 3'd0, 18'd0);   // PUSH R0
        dut.imem[8]  = enc(OP_SUBI, 3'd0, 3'd0, 3'd0, 18'd1);   // R0 -= 1
        dut.imem[9]  = enc(OP_CALL, 3'd0, 3'd0, 3'd0, 18'd3);   // CALL fact
        dut.imem[10] = enc(OP_POP,  3'd0, 3'd0, 3'd0, 18'd0);   // POP R0
        dut.imem[11] = enc(OP_MUL,  3'd1, 3'd1, 3'd0, 18'd0);   // R1 = R1 * R0
        dut.imem[12] = enc(OP_RET,  3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[2] Factorielle RÉCURSIVE 10!  : R1 = %0d (attendu 3628800) [%s] | %0d cycles (%0d ns à 100 MHz)",
                 out_r1, (out_r1 == 32'd3628800) ? "OK" : "ERREUR", cycle_count, cycle_count * 10);
        if (out_r1 == 32'd3628800) pass_count = pass_count + 1;

        // -----------------------------------------------------------------
        // TEST 3: Euclid GCD(1071, 462) = 21
        // -----------------------------------------------------------------
        clear_mem();
        dut.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd1071); // R0 = 1071
        dut.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd462);  // R1 = 462
        dut.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd0);    // CMP R1, 0
        dut.imem[3] = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd8);    // JZ done
        dut.imem[4] = enc(OP_MOD,  3'd2, 3'd0, 3'd1, 18'd0);    // R2 = R0 % R1
        dut.imem[5] = enc(OP_MOV,  3'd0, 3'd1, 3'd0, 18'd0);    // R0 = R1
        dut.imem[6] = enc(OP_MOV,  3'd1, 3'd2, 3'd0, 18'd0);    // R1 = R2
        dut.imem[7] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);    // JMP loop
        dut.imem[8] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[3] PGCD d'Euclide (1071, 462) : R0 = %0d (attendu 21)      [%s] | %0d cycles (%0d ns à 100 MHz)",
                 out_r0, (out_r0 == 32'd21) ? "OK" : "ERREUR", cycle_count, cycle_count * 10);
        if (out_r0 == 32'd21) pass_count = pass_count + 1;

        // -----------------------------------------------------------------
        // TEST 4: RAM array sum (100+250+400+125+25 = 900)
        // -----------------------------------------------------------------
        clear_mem();
        dut.dmem[0] = 32'd100;
        dut.dmem[1] = 32'd250;
        dut.dmem[2] = 32'd400;
        dut.dmem[3] = 32'd125;
        dut.dmem[4] = 32'd25;
        dut.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);    // R0 = somme = 0
        dut.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd0);    // R1 = index i = 0
        dut.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd5);    // CMP R1, 5
        dut.imem[3] = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd8);    // JZ done
        dut.imem[4] = enc(OP_LOAD, 3'd2, 3'd1, 3'd0, 18'd0);    // R2 = RAM[R1]
        dut.imem[5] = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0);    // R0 += R2
        dut.imem[6] = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);    // R1 += 1
        dut.imem[7] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);    // JMP loop
        dut.imem[8] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[4] Somme tableau en RAM       : R0 = %0d (attendu 900)     [%s] | %0d cycles (%0d ns à 100 MHz)",
                 out_r0, (out_r0 == 32'd900) ? "OK" : "ERREUR", cycle_count, cycle_count * 10);
        if (out_r0 == 32'd900) pass_count = pass_count + 1;

        $display("\n=== VERDICT SIMULATION VERILOG : %0d/4 PASS (forme d'onde sauvegardée : cpu32.vcd) ===", pass_count);
        $finish;
    end
endmodule

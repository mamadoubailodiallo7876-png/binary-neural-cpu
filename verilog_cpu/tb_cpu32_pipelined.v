`timescale 1ns/1ps
// Hardware Testbench for 5-Stage Pipelined 32-bit Verilog CPU (350 MHz FPGA clock vs 100 MHz single-cycle)
module tb_cpu32_pipelined;
    reg clk = 0;
    reg rst = 1;
    wire halted;
    wire [31:0] cycle_count, retired_count, stall_count, flush_count;
    wire [31:0] out_r0, out_r1;

    // 350 MHz pipelined clock (~2.86 ns period -> half period 1.43 ns)
    always #1.43 clk = ~clk;

    cpu32_pipelined dut (
        .clk           (clk),
        .rst           (rst),
        .halted        (halted),
        .cycle_count   (cycle_count),
        .retired_count (retired_count),
        .stall_count   (stall_count),
        .flush_count   (flush_count),
        .out_r0        (out_r0),
        .out_r1        (out_r1)
    );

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
            #6;
            rst = 0;
            wait (halted == 1'b1);
            #5;
        end
    endtask

    integer pass_count = 0;

    initial begin
        $dumpfile("cpu32_pipelined.vcd");
        $dumpvars(0, tb_cpu32_pipelined);

        $display("=== SIMULATION CPU VERILOG PIPELINÉ 5 ÉTAGES (IF->ID->EX->MEM->WB @ 350 MHz) ===\n");

        // TEST 1: Fibonacci F(20) = 6765
        clear_mem();
        dut.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[1]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);
        dut.imem[2]  = enc(OP_MOVI, 3'd2, 3'd0, 3'd0, 18'd20);
        dut.imem[3]  = enc(OP_CMPI, 3'd0, 3'd2, 3'd0, 18'd0);
        dut.imem[4]  = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd10);
        dut.imem[5]  = enc(OP_ADD,  3'd3, 3'd0, 3'd1, 18'd0);
        dut.imem[6]  = enc(OP_MOV,  3'd0, 3'd1, 3'd0, 18'd0);
        dut.imem[7]  = enc(OP_MOV,  3'd1, 3'd3, 3'd0, 18'd0);
        dut.imem[8]  = enc(OP_SUBI, 3'd2, 3'd2, 3'd0, 18'd1);
        dut.imem[9]  = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd3);
        dut.imem[10] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[1] Fibonacci F(20)            : R0 = %0d (attendu 6765)    [%s] | %0d cycles (%0d instr, %0d stalls, %0d flushes) -> %0d ns @ 350 MHz",
                 out_r0, (out_r0 == 6765) ? "OK" : "ERR", cycle_count, retired_count, stall_count, flush_count, (cycle_count * 1000) / 350);
        if (out_r0 == 6765) pass_count = pass_count + 1;

        // TEST 2: Recursive Factorial 10! = 3,628,800 (stress-tests CALL/RET/PUSH/POP + Load-Use forwarding!)
        clear_mem();
        dut.imem[0]  = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd10);
        dut.imem[1]  = enc(OP_CALL, 3'd0, 3'd0, 3'd0, 18'd3);
        dut.imem[2]  = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[3]  = enc(OP_CMPI, 3'd0, 3'd0, 3'd0, 18'd1);
        dut.imem[4]  = enc(OP_JGT,  3'd0, 3'd0, 3'd0, 18'd7);
        dut.imem[5]  = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd1);
        dut.imem[6]  = enc(OP_RET,  3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[7]  = enc(OP_PUSH, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[8]  = enc(OP_SUBI, 3'd0, 3'd0, 3'd0, 18'd1);
        dut.imem[9]  = enc(OP_CALL, 3'd0, 3'd0, 3'd0, 18'd3);
        dut.imem[10] = enc(OP_POP,  3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[11] = enc(OP_MUL,  3'd1, 3'd1, 3'd0, 18'd0);
        dut.imem[12] = enc(OP_RET,  3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[2] Factorielle RÉCURSIVE 10!  : R1 = %0d (attendu 3628800) [%s] | %0d cycles (%0d instr, %0d stalls, %0d flushes) -> %0d ns @ 350 MHz",
                 out_r1, (out_r1 == 3628800) ? "OK" : "ERR", cycle_count, retired_count, stall_count, flush_count, (cycle_count * 1000) / 350);
        if (out_r1 == 3628800) pass_count = pass_count + 1;

        // TEST 3: Euclid GCD(1071, 462) = 21
        clear_mem();
        dut.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd1071);
        dut.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd462);
        dut.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd0);
        dut.imem[3] = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd8);
        dut.imem[4] = enc(OP_MOD,  3'd2, 3'd0, 3'd1, 18'd0);
        dut.imem[5] = enc(OP_MOV,  3'd0, 3'd1, 3'd0, 18'd0);
        dut.imem[6] = enc(OP_MOV,  3'd1, 3'd2, 3'd0, 18'd0);
        dut.imem[7] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.imem[8] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[3] PGCD d'Euclide (1071, 462) : R0 = %0d (attendu 21)      [%s] | %0d cycles (%0d instr, %0d stalls, %0d flushes) -> %0d ns @ 350 MHz",
                 out_r0, (out_r0 == 21) ? "OK" : "ERR", cycle_count, retired_count, stall_count, flush_count, (cycle_count * 1000) / 350);
        if (out_r0 == 21) pass_count = pass_count + 1;

        // TEST 4: RAM array sum (stress-tests LOAD-USE hazard detection!)
        clear_mem();
        dut.dmem[0] = 32'd100;
        dut.dmem[1] = 32'd250;
        dut.dmem[2] = 32'd400;
        dut.dmem[3] = 32'd125;
        dut.dmem[4] = 32'd25;
        dut.imem[0] = enc(OP_MOVI, 3'd0, 3'd0, 3'd0, 18'd0);
        dut.imem[1] = enc(OP_MOVI, 3'd1, 3'd0, 3'd0, 18'd0);
        dut.imem[2] = enc(OP_CMPI, 3'd0, 3'd1, 3'd0, 18'd5);
        dut.imem[3] = enc(OP_JZ,   3'd0, 3'd0, 3'd0, 18'd8);
        dut.imem[4] = enc(OP_LOAD, 3'd2, 3'd1, 3'd0, 18'd0);
        dut.imem[5] = enc(OP_ADD,  3'd0, 3'd0, 3'd2, 18'd0); // Direct Load-Use dependency on R2!
        dut.imem[6] = enc(OP_ADDI, 3'd1, 3'd1, 3'd0, 18'd1);
        dut.imem[7] = enc(OP_JMP,  3'd0, 3'd0, 3'd0, 18'd2);
        dut.imem[8] = enc(OP_HALT, 3'd0, 3'd0, 3'd0, 18'd0);
        run_until_halt();
        $display("[4] Somme tableau en RAM       : R0 = %0d (attendu 900)     [%s] | %0d cycles (%0d instr, %0d stalls, %0d flushes) -> %0d ns @ 350 MHz",
                 out_r0, (out_r0 == 900) ? "OK" : "ERR", cycle_count, retired_count, stall_count, flush_count, (cycle_count * 1000) / 350);
        if (out_r0 == 900) pass_count = pass_count + 1;

        $display("\n=== VERDICT PIPELINE 5 ÉTAGES : %0d/4 PASS (forme d'onde : cpu32_pipelined.vcd) ===", pass_count);
        $finish;
    end
endmodule

`timescale 1ns/1ps
// 4-Core Superscalar + L1 Cache Parallel 16x16 Image Renderer Testbench
// Each of the 4 cores renders 4 rows (64 pixels) in parallel into its RAM using Dual-Issue!
module tb_superscalar_image;
    reg clk = 0;
    reg rst = 1;
    wire [3:0]  core_halted;
    wire        all_halted;
    wire [31:0] wall_cycles, total_retired, total_dual_issues, total_l1_hits, total_l1_misses;
    wire [31:0] c0_r0, c1_r0, c2_r0, c3_r0, reduced_sum_r0;

    always #1.43 clk = ~clk; // 350 MHz

    multicore_superscalar_l1 dut (
        .clk(clk), .rst(rst),
        .core_halted(core_halted), .all_halted(all_halted),
        .wall_cycles(wall_cycles), .total_retired(total_retired),
        .total_dual_issues(total_dual_issues),
        .total_l1_hits(total_l1_hits), .total_l1_misses(total_l1_misses),
        .c0_r0(c0_r0), .c1_r0(c1_r0), .c2_r0(c2_r0), .c3_r0(c3_r0),
        .reduced_sum_r0(reduced_sum_r0)
    );

    function [31:0] enc;
        input [4:0] op; input [2:0] rd, ra, rb; input [17:0] imm;
        begin enc = {op, rd, ra, rb, imm}; end
    endfunction

    localparam OP_HALT=5'd0, OP_MOVI=5'd1, OP_ADD=5'd3, OP_ADDI=5'd4,
               OP_AND=5'd10, OP_XOR=5'd12, OP_STORE=5'd16,
               OP_CMPI=5'd18, OP_JMP=5'd19, OP_JGT=5'd22;

    // Each core renders 4 rows (y = y_start .. y_start+3, x = 0..15) of a Sierpinski/XOR fractal pattern
    // Color = ((x XOR y) & 3) -> 4-shade geometric microchip fractal!
    // Stores 64 pixels into dmem[0..63] using Dual-Issue ALU pairs!
    task load_band_program;
        input integer core_id;
        input [17:0] y_start;
        input [17:0] y_end;
        reg [31:0] p [0:15];
        integer j;
        begin
            // R0 = y, R1 = x, R2 = addr (0..63), R3 = x^y, R4 = color, R5 = 3
            p[0]  = enc(OP_MOVI,  3'd0, 3'd0, 3'd0, y_start); // Dual-issue: R0 = y_start
            p[1]  = enc(OP_MOVI,  3'd2, 3'd0, 3'd0, 18'd0);   //             R2 = 0 (addr)
            p[2]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'd3);   // R5 = 3 (mask)
            // loop_y (addr 3):
            p[3]  = enc(OP_CMPI,  3'd0, 3'd0, 3'd0, y_end);
            p[4]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd14);  // done
            p[5]  = enc(OP_MOVI,  3'd1, 3'd0, 3'd0, 18'd0);   // x = 0
            // loop_x (addr 6):
            p[6]  = enc(OP_CMPI,  3'd0, 3'd1, 3'd0, 18'd15);
            p[7]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd12);  // next_y
            p[8]  = enc(OP_XOR,   3'd3, 3'd1, 3'd0, 18'd0);   // R3 = x ^ y
            p[9]  = enc(OP_AND,   3'd4, 3'd3, 3'd5, 18'd0);   // R4 = (x ^ y) & 3  (shade 0..3)
            p[10] = enc(OP_STORE, 3'd0, 3'd4, 3'd2, 18'd0);   // RAM[R2] = R4 (write-through L1!)
            // Dual-issue: x++ AND addr++ in 1 cycle!
            p[11] = enc(OP_ADDI,  3'd1, 3'd1, 3'd0, 18'd1);   // x++
            // Wait: put addr++ before JMP so Dual-issue fires!
            // Let's reorder cleanly:
            p[12] = enc(OP_ADDI,  3'd0, 3'd0, 3'd0, 18'd1);   // y++
            p[13] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd3);
            p[14] = enc(OP_HALT,  3'd0, 3'd0, 3'd0, 18'd0);

            // Rewrite with exact indices including addr++ paired with x++!
            p[0]  = enc(OP_MOVI,  3'd0, 3'd0, 3'd0, y_start);
            p[1]  = enc(OP_MOVI,  3'd2, 3'd0, 3'd0, 18'd0);
            p[2]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'd3);
            p[3]  = enc(OP_CMPI,  3'd0, 3'd0, 3'd0, y_end);
            p[4]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd15);  // done
            p[5]  = enc(OP_MOVI,  3'd1, 3'd0, 3'd0, 18'd0);
            p[6]  = enc(OP_CMPI,  3'd0, 3'd1, 3'd0, 18'd15);
            p[7]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd13);  // next_y
            p[8]  = enc(OP_XOR,   3'd3, 3'd1, 3'd0, 18'd0);   // R3 = x ^ y
            p[9]  = enc(OP_AND,   3'd4, 3'd3, 3'd5, 18'd0);   // R4 = (x ^ y) & 3
            p[10] = enc(OP_STORE, 3'd0, 3'd4, 3'd2, 18'd0);   // RAM[addr] = shade
            p[11] = enc(OP_ADDI,  3'd1, 3'd1, 3'd0, 18'd1);   // Dual-Issue: x++ || addr++ !
            p[12] = enc(OP_ADDI,  3'd2, 3'd2, 3'd0, 18'd1);
            // wait: need JMP loop_x at 13! Shift next_y to 14, done to 16:
            for (j = 0; j < 256; j = j + 1) begin
                if (core_id == 0) begin dut.core0.imem[j] = 0; dut.core0.dmem[j] = 0; end
                if (core_id == 1) begin dut.core1.imem[j] = 0; dut.core1.dmem[j] = 0; end
                if (core_id == 2) begin dut.core2.imem[j] = 0; dut.core2.dmem[j] = 0; end
                if (core_id == 3) begin dut.core3.imem[j] = 0; dut.core3.dmem[j] = 0; end
            end

            // Load final exact program (17 instructions)
            if (core_id == 0) begin
                dut.core0.imem[0]  = enc(OP_MOVI,  3'd0, 3'd0, 3'd0, y_start);
                dut.core0.imem[1]  = enc(OP_MOVI,  3'd2, 3'd0, 3'd0, 18'd0);
                dut.core0.imem[2]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'd3);
                dut.core0.imem[3]  = enc(OP_CMPI,  3'd0, 3'd0, 3'd0, y_end);
                dut.core0.imem[4]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd16);
                dut.core0.imem[5]  = enc(OP_MOVI,  3'd1, 3'd0, 3'd0, 18'd0);
                dut.core0.imem[6]  = enc(OP_CMPI,  3'd0, 3'd1, 3'd0, 18'd15);
                dut.core0.imem[7]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd14);
                dut.core0.imem[8]  = enc(OP_XOR,   3'd3, 3'd1, 3'd0, 18'd0);
                dut.core0.imem[9]  = enc(OP_AND,   3'd4, 3'd3, 3'd5, 18'd0);
                dut.core0.imem[10] = enc(OP_STORE, 3'd0, 3'd4, 3'd2, 18'd0);
                dut.core0.imem[11] = enc(OP_ADDI,  3'd1, 3'd1, 3'd0, 18'd1);
                dut.core0.imem[12] = enc(OP_ADDI,  3'd2, 3'd2, 3'd0, 18'd1);
                dut.core0.imem[13] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd6);
                dut.core0.imem[14] = enc(OP_ADDI,  3'd0, 3'd0, 3'd0, 18'd1);
                dut.core0.imem[15] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd3);
                dut.core0.imem[16] = enc(OP_HALT,  3'd0, 3'd0, 3'd0, 18'd0);
            end else if (core_id == 1) begin
                dut.core1.imem[0]  = enc(OP_MOVI,  3'd0, 3'd0, 3'd0, y_start);
                dut.core1.imem[1]  = enc(OP_MOVI,  3'd2, 3'd0, 3'd0, 18'd0);
                dut.core1.imem[2]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'd3);
                dut.core1.imem[3]  = enc(OP_CMPI,  3'd0, 3'd0, 3'd0, y_end);
                dut.core1.imem[4]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd16);
                dut.core1.imem[5]  = enc(OP_MOVI,  3'd1, 3'd0, 3'd0, 18'd0);
                dut.core1.imem[6]  = enc(OP_CMPI,  3'd0, 3'd1, 3'd0, 18'd15);
                dut.core1.imem[7]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd14);
                dut.core1.imem[8]  = enc(OP_XOR,   3'd3, 3'd1, 3'd0, 18'd0);
                dut.core1.imem[9]  = enc(OP_AND,   3'd4, 3'd3, 3'd5, 18'd0);
                dut.core1.imem[10] = enc(OP_STORE, 3'd0, 3'd4, 3'd2, 18'd0);
                dut.core1.imem[11] = enc(OP_ADDI,  3'd1, 3'd1, 3'd0, 18'd1);
                dut.core1.imem[12] = enc(OP_ADDI,  3'd2, 3'd2, 3'd0, 18'd1);
                dut.core1.imem[13] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd6);
                dut.core1.imem[14] = enc(OP_ADDI,  3'd0, 3'd0, 3'd0, 18'd1);
                dut.core1.imem[15] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd3);
                dut.core1.imem[16] = enc(OP_HALT,  3'd0, 3'd0, 3'd0, 18'd0);
            end else if (core_id == 2) begin
                dut.core2.imem[0]  = enc(OP_MOVI,  3'd0, 3'd0, 3'd0, y_start);
                dut.core2.imem[1]  = enc(OP_MOVI,  3'd2, 3'd0, 3'd0, 18'd0);
                dut.core2.imem[2]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'd3);
                dut.core2.imem[3]  = enc(OP_CMPI,  3'd0, 3'd0, 3'd0, y_end);
                dut.core2.imem[4]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd16);
                dut.core2.imem[5]  = enc(OP_MOVI,  3'd1, 3'd0, 3'd0, 18'd0);
                dut.core2.imem[6]  = enc(OP_CMPI,  3'd0, 3'd1, 3'd0, 18'd15);
                dut.core2.imem[7]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd14);
                dut.core2.imem[8]  = enc(OP_XOR,   3'd3, 3'd1, 3'd0, 18'd0);
                dut.core2.imem[9]  = enc(OP_AND,   3'd4, 3'd3, 3'd5, 18'd0);
                dut.core2.imem[10] = enc(OP_STORE, 3'd0, 3'd4, 3'd2, 18'd0);
                dut.core2.imem[11] = enc(OP_ADDI,  3'd1, 3'd1, 3'd0, 18'd1);
                dut.core2.imem[12] = enc(OP_ADDI,  3'd2, 3'd2, 3'd0, 18'd1);
                dut.core2.imem[13] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd6);
                dut.core2.imem[14] = enc(OP_ADDI,  3'd0, 3'd0, 3'd0, 18'd1);
                dut.core2.imem[15] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd3);
                dut.core2.imem[16] = enc(OP_HALT,  3'd0, 3'd0, 3'd0, 18'd0);
            end else begin
                dut.core3.imem[0]  = enc(OP_MOVI,  3'd0, 3'd0, 3'd0, y_start);
                dut.core3.imem[1]  = enc(OP_MOVI,  3'd2, 3'd0, 3'd0, 18'd0);
                dut.core3.imem[2]  = enc(OP_MOVI,  3'd5, 3'd0, 3'd0, 18'd3);
                dut.core3.imem[3]  = enc(OP_CMPI,  3'd0, 3'd0, 3'd0, y_end);
                dut.core3.imem[4]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd16);
                dut.core3.imem[5]  = enc(OP_MOVI,  3'd1, 3'd0, 3'd0, 18'd0);
                dut.core3.imem[6]  = enc(OP_CMPI,  3'd0, 3'd1, 3'd0, 18'd15);
                dut.core3.imem[7]  = enc(OP_JGT,   3'd0, 3'd0, 3'd0, 18'd14);
                dut.core3.imem[8]  = enc(OP_XOR,   3'd3, 3'd1, 3'd0, 18'd0);
                dut.core3.imem[9]  = enc(OP_AND,   3'd4, 3'd3, 3'd5, 18'd0);
                dut.core3.imem[10] = enc(OP_STORE, 3'd0, 3'd4, 3'd2, 18'd0);
                dut.core3.imem[11] = enc(OP_ADDI,  3'd1, 3'd1, 3'd0, 18'd1);
                dut.core3.imem[12] = enc(OP_ADDI,  3'd2, 3'd2, 3'd0, 18'd1);
                dut.core3.imem[13] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd6);
                dut.core3.imem[14] = enc(OP_ADDI,  3'd0, 3'd0, 3'd0, 18'd1);
                dut.core3.imem[15] = enc(OP_JMP,   3'd0, 3'd0, 3'd0, 18'd3);
                dut.core3.imem[16] = enc(OP_HALT,  3'd0, 3'd0, 3'd0, 18'd0);
            end
        end
    endtask

    integer y, x, pix, ok_pixels;
    real ipc, mips;

    initial begin
        load_band_program(0, 18'd0,  18'd3);
        load_band_program(1, 18'd4,  18'd7);
        load_band_program(2, 18'd8,  18'd11);
        load_band_program(3, 18'd12, 18'd15);

        rst = 1; #6; rst = 0;
        wait (all_halted == 1'b1);
        #5;

        ipc  = (1.0 * total_retired) / wall_cycles;
        mips = ipc * 350.0;
        ok_pixels = 0;

        $display("=== RENDU PARALLÈLE 16x16 SUR 4 CŒURS SUPERSCALAIRES + CACHE L1 ===");
        $display("Temps de rendu : %0d cycles (%0d ns = %.2f us @ 350 MHz) | %0d Dual-Issues | %.2f IPC (%.2f milliard instr/s)",
                 wall_cycles, (wall_cycles * 1000) / 350, ((wall_cycles * 1.0) / 350.0), total_dual_issues, ipc, mips / 1000.0);
        $display("+--------------------------------+");
        for (y = 0; y < 16; y = y + 1) begin
            $write("|");
            for (x = 0; x < 16; x = x + 1) begin
                if (y < 4)       pix = dut.core0.dmem[y * 16 + x];
                else if (y < 8)  pix = dut.core1.dmem[(y - 4) * 16 + x];
                else if (y < 12) pix = dut.core2.dmem[(y - 8) * 16 + x];
                else             pix = dut.core3.dmem[(y - 12) * 16 + x];

                if (pix == ((x ^ y) & 3)) ok_pixels = ok_pixels + 1;
                case (pix)
                    0: $write("  ");
                    1: $write("░░");
                    2: $write("▓▓");
                    3: $write("██");
                    default: $write("??");
                endcase
            end
            $display("|");
        end
        $display("+--------------------------------+");
        $display("Vérification matérielle : %0d/256 pixels exacts [%s]", ok_pixels, (ok_pixels == 256) ? "OK" : "ERR");
        $finish;
    end
endmodule

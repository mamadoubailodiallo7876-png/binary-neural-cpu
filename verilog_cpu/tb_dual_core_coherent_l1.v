`timescale 1ns/1ps
// Testbench: Dual-Core Hardware MESI Snooping Cache Coherency Protocol!
// Verifies full MESI lifecycle: I -> E -> M -> S (cache-to-cache intervention) -> I (BusRdX invalidation) -> S!
module tb_dual_core_coherent_l1;
    reg         clk = 0, rst = 1;
    reg         c0_req = 0, c0_we = 0, c1_req = 0, c1_we = 0;
    reg  [7:0]  c0_addr = 8'd0, c1_addr = 8'd0;
    reg  [31:0] c0_wdata = 32'd0, c1_wdata = 32'd0;
    wire [31:0] c0_rdata, c1_rdata, snoop_interventions, snoop_invalidations;
    wire        c0_ack, c1_ack;
    wire [1:0]  c0_state_dbg, c1_state_dbg;

    always #1.43 clk = ~clk;

    dual_core_coherent_l1 dut (
        .clk(clk), .rst(rst),
        .c0_req(c0_req), .c0_we(c0_we), .c0_addr(c0_addr), .c0_wdata(c0_wdata),
        .c0_rdata(c0_rdata), .c0_ack(c0_ack),
        .c1_req(c1_req), .c1_we(c1_we), .c1_addr(c1_addr), .c1_wdata(c1_wdata),
        .c1_rdata(c1_rdata), .c1_ack(c1_ack),
        .snoop_interventions(snoop_interventions), .snoop_invalidations(snoop_invalidations),
        .c0_state_dbg(c0_state_dbg), .c1_state_dbg(c1_state_dbg)
    );

    localparam ST_I=2'b00, ST_S=2'b01, ST_E=2'b10, ST_M=2'b11;
    integer i, errs;

    task do_c0(input we, input [7:0] a, input [31:0] wd);
        begin
            @(negedge clk); c0_req = 1; c0_we = we; c0_addr = a; c0_wdata = wd;
            @(posedge clk); #0.1;
            @(negedge clk); c0_req = 0; c0_we = 0;
        end
    endtask

    task do_c1(input we, input [7:0] a, input [31:0] wd);
        begin
            @(negedge clk); c1_req = 1; c1_we = we; c1_addr = a; c1_wdata = wd;
            @(posedge clk); #0.1;
            @(negedge clk); c1_req = 0; c1_we = 0;
        end
    endtask

    initial begin
        errs = 0;
        for (i = 0; i < 256; i = i + 1) dut.dram[i] = 32'h0000_1000 + i;
        #4; rst = 0;

        // 1. Core 0 reads 0x05 -> Exclusive (E)
        do_c0(0, 8'h05, 0);
        if (c0_rdata !== 32'h0000_1005 || c0_state_dbg !== ST_E) errs = errs + 1;

        // 2. Core 0 writes 0x05 = 0x12345678 -> Silent upgrade E -> M (DRAM still has old 0x1005!)
        do_c0(1, 8'h05, 32'h1234_5678);
        if (c0_state_dbg !== ST_M || dut.dram[8'h05] !== 32'h0000_1005) errs = errs + 1;

        // 3. Core 1 reads 0x05 -> Snooping intervention! Core 0 flushes M -> S, Core 1 gets 0x12345678 in S!
        do_c1(0, 8'h05, 0);
        if (c1_rdata !== 32'h1234_5678 || c0_state_dbg !== ST_S || c1_state_dbg !== ST_S ||
            dut.dram[8'h05] !== 32'h1234_5678) errs = errs + 1;

        // 4. Core 1 writes 0x05 = 0xCAFEBABE -> BusRdX invalidates Core 0 (S -> I), Core 1 -> M!
        do_c1(1, 8'h05, 32'hCAFE_BABE);
        if (c0_state_dbg !== ST_I || c1_state_dbg !== ST_M) errs = errs + 1;

        // 5. Core 0 reads 0x05 -> Misses (Invalidated), snoops Core 1 (M -> S), gets 0xCAFEBABE!
        do_c0(0, 8'h05, 0);
        if (c0_rdata !== 32'hCAFE_BABE || c0_state_dbg !== ST_S || c1_state_dbg !== ST_S ||
            dut.dram[8'h05] !== 32'hCAFE_BABE) errs = errs + 1;

        $display("=== TEST COHÉRENCE DE CACHE DUAL-CORE MESI (SNOOPING BUSRD / BUSRDX) ===");
        $display("  Transitions MESI vérifiées : I->E->M->S (intervention)->I (BusRdX)->S (0 erreur : %0d)", errs);
        $display("  Interventions cache-à-cache (M->S) : %0d | Invalidations BusRdX : %0d",
                 snoop_interventions, snoop_invalidations);
        $display("  Valeur finale cohérente C0=0x%08X | C1=0x%08X | DRAM=0x%08X",
                 c0_rdata, dut.c1_data[5], dut.dram[8'h05]);
        $display("=== VERDICT COHÉRENCE DUAL-CORE MESI : %s ===",
                 (errs == 0 && snoop_interventions == 2 && snoop_invalidations == 1) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

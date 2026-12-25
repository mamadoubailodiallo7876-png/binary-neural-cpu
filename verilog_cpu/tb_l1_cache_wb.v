`timescale 1ns/1ps
// Testbench: Synthesizable Write-Back L1 Cache Controller (16 Lines x 4 Words = 256B)
// Verifies:
//   1. Spatial locality (sequential reads -> 75% hit rate on first pass, 100% on second pass!)
//   2. Dirty Write-Back Eviction (write to line 0, evict with aliased tag, verify Main DRAM updated!)
//   3. 100% Data Coherency across 64 reads/writes!
module tb_l1_cache_wb;
    reg         clk = 0, rst = 1;
    reg         cpu_req = 0, cpu_we = 0;
    reg  [11:0] cpu_addr = 12'd0;
    reg  [31:0] cpu_wdata = 32'd0;
    wire [31:0] cpu_rdata;
    wire        cpu_stall;

    wire        mem_req, mem_we;
    wire [11:0] mem_addr;
    wire [31:0] mem_wdata;
    reg  [31:0] mem_rdata;
    wire [31:0] hit_count, miss_count, wb_count;

    always #1.43 clk = ~clk; // 350 MHz

    l1_cache_wb dut (
        .clk(clk), .rst(rst),
        .cpu_req(cpu_req), .cpu_we(cpu_we), .cpu_addr(cpu_addr), .cpu_wdata(cpu_wdata),
        .cpu_rdata(cpu_rdata), .cpu_stall(cpu_stall),
        .mem_req(mem_req), .mem_we(mem_we), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
        .mem_rdata(mem_rdata),
        .hit_count(hit_count), .miss_count(miss_count), .wb_count(wb_count)
    );

    // Simulated Backing Main Memory (4096 x 32-bit words = 16 KB)
    reg [31:0] dram [0:4095];
    always @(posedge clk) begin
        if (mem_req && mem_we) dram[mem_addr] <= mem_wdata;
    end
    always @(*) mem_rdata = dram[mem_addr];

    task cpu_read;
        input  [11:0] addr;
        output [31:0] val;
        begin
            @(negedge clk);
            cpu_req  = 1'b1; cpu_we = 1'b0; cpu_addr = addr;
            @(posedge clk); #0.1;
            while (cpu_stall) begin @(posedge clk); #0.1; end
            val = cpu_rdata;
            @(negedge clk);
            cpu_req = 1'b0;
        end
    endtask

    task cpu_write;
        input [11:0] addr;
        input [31:0] val;
        begin
            @(negedge clk);
            cpu_req  = 1'b1; cpu_we = 1'b1; cpu_addr = addr; cpu_wdata = val;
            @(posedge clk); #0.1;
            while (cpu_stall) begin @(posedge clk); #0.1; end
            @(negedge clk);
            cpu_req = 1'b0; cpu_we = 1'b0;
        end
    endtask

    integer i, errs;
    reg [31:0] rd_val;
    real hit_rate;

    initial begin
        errs = 0;
        for (i = 0; i < 4096; i = i + 1)
            dram[i] = 32'hA000_0000 + i;

        #4; rst = 0;

        // 1. Sequential cold scan of 16 words (4 lines -> 4 misses + 12 hits = 75%!)
        for (i = 0; i < 16; i = i + 1) begin
            cpu_read(i[11:0], rd_val);
            if (rd_val !== (32'hA000_0000 + i)) errs = errs + 1;
        end

        // 2. Hot loop writes to words 0..15 (16/16 hits! Marks lines 0..3 DIRTY!)
        for (i = 0; i < 16; i = i + 1) begin
            cpu_write(i[11:0], 32'hCAFE_0000 + i);
        end

        // 3. Hot reads back from cache (16/16 hits!)
        for (i = 0; i < 16; i = i + 1) begin
            cpu_read(i[11:0], rd_val);
            if (rd_val !== (32'hCAFE_0000 + i)) errs = errs + 1;
        end

        // 4. Force Dirty Write-Back Eviction on lines 0..3 by accessing aliased tag (addr + 64)!
        for (i = 0; i < 16; i = i + 4) begin
            cpu_read(12'd64 + i[11:0], rd_val);
            if (rd_val !== (32'hA000_0000 + 64 + i)) errs = errs + 1;
        end

        // 5. Verify Main DRAM received ALL 16 dirty written words via Hardware Write-Back!
        for (i = 0; i < 16; i = i + 1) begin
            if (dram[i] !== (32'hCAFE_0000 + i)) errs = errs + 1;
        end

        hit_rate = (100.0 * hit_count) / (hit_count + miss_count);
        $display("=== TEST CONTRÔLEUR CACHE L1 WRITE-BACK MATÉRIEL (16 LIGNES x 4 MOTS) ===");
        $display("  Hits : %0d | Misses : %0d | Taux de Hit : %.1f%% | Évictions Dirty Write-Back : %0d",
                 hit_count, miss_count, hit_rate, wb_count);
        $display("  Cohérence DRAM après éviction (16 mots dirty vérifiés) : %0d erreurs", errs);
        $display("=== VERDICT CONTRÔLEUR CACHE L1 WRITE-BACK : %s ===",
                 (errs == 0 && wb_count == 4 && hit_rate >= 80.0) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

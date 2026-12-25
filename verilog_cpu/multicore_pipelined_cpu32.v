// Synthesizable 4-Core 5-Stage Pipelined 32-bit Processor with 2-Bit Branch Predictors
module multicore_pipelined_cpu32 (
    input  wire        clk,
    input  wire        rst,
    output wire [3:0]  core_halted,
    output wire        all_halted,
    output reg  [31:0] wall_cycles,
    output wire [31:0] total_retired,
    output wire [31:0] total_flushes,
    output wire [31:0] total_bp_hits,
    output wire [31:0] total_bp_misses,
    output wire [31:0] c0_r0, c0_r1,
    output wire [31:0] c1_r0, c1_r1,
    output wire [31:0] c2_r0, c2_r1,
    output wire [31:0] c3_r0, c3_r1,
    output wire [31:0] reduced_sum_r0
);
    wire [31:0] cyc0, cyc1, cyc2, cyc3;
    wire [31:0] ret0, ret1, ret2, ret3;
    wire [31:0] stl0, stl1, stl2, stl3;
    wire [31:0] fls0, fls1, fls2, fls3;
    wire [31:0] bph0, bph1, bph2, bph3;
    wire [31:0] bpm0, bpm1, bpm2, bpm3;

    cpu32_pipelined_bp core0 (
        .clk(clk), .rst(rst), .halted(core_halted[0]), .cycle_count(cyc0),
        .retired_count(ret0), .stall_count(stl0), .flush_count(fls0),
        .bp_hits(bph0), .bp_misses(bpm0), .out_r0(c0_r0), .out_r1(c0_r1)
    );
    cpu32_pipelined_bp core1 (
        .clk(clk), .rst(rst), .halted(core_halted[1]), .cycle_count(cyc1),
        .retired_count(ret1), .stall_count(stl1), .flush_count(fls1),
        .bp_hits(bph1), .bp_misses(bpm1), .out_r0(c1_r0), .out_r1(c1_r1)
    );
    cpu32_pipelined_bp core2 (
        .clk(clk), .rst(rst), .halted(core_halted[2]), .cycle_count(cyc2),
        .retired_count(ret2), .stall_count(stl2), .flush_count(fls2),
        .bp_hits(bph2), .bp_misses(bpm2), .out_r0(c2_r0), .out_r1(c2_r1)
    );
    cpu32_pipelined_bp core3 (
        .clk(clk), .rst(rst), .halted(core_halted[3]), .cycle_count(cyc3),
        .retired_count(ret3), .stall_count(stl3), .flush_count(fls3),
        .bp_hits(bph3), .bp_misses(bpm3), .out_r0(c3_r0), .out_r1(c3_r1)
    );

    assign all_halted      = &core_halted;
    assign reduced_sum_r0  = c0_r0 + c1_r0 + c2_r0 + c3_r0;
    assign total_retired   = ret0 + ret1 + ret2 + ret3;
    assign total_flushes   = fls0 + fls1 + fls2 + fls3;
    assign total_bp_hits   = bph0 + bph1 + bph2 + bph3;
    assign total_bp_misses = bpm0 + bpm1 + bpm2 + bpm3;

    always @(posedge clk or posedge rst) begin
        if (rst) wall_cycles <= 32'd0;
        else if (!all_halted) wall_cycles <= wall_cycles + 32'd1;
    end
endmodule

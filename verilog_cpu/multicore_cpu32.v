// Synthesizable 4-Core 32-bit Hardware Processor in Verilog
// Instantiates 4 parallel cpu32 cores on the same clock with hardware barrier + sum reducer
module multicore_cpu32 (
    input  wire        clk,
    input  wire        rst,
    output wire [3:0]  core_halted,
    output wire        all_halted,
    output reg  [31:0] wall_cycles,
    output wire [31:0] total_core_cycles,
    output wire [31:0] c0_r0, c0_r1,
    output wire [31:0] c1_r0, c1_r1,
    output wire [31:0] c2_r0, c2_r1,
    output wire [31:0] c3_r0, c3_r1,
    output wire [31:0] reduced_sum_r0
);
    wire [31:0] cyc0, cyc1, cyc2, cyc3;

    cpu32 core0 (.clk(clk), .rst(rst), .halted(core_halted[0]), .cycle_count(cyc0), .out_r0(c0_r0), .out_r1(c0_r1));
    cpu32 core1 (.clk(clk), .rst(rst), .halted(core_halted[1]), .cycle_count(cyc1), .out_r0(c1_r0), .out_r1(c1_r1));
    cpu32 core2 (.clk(clk), .rst(rst), .halted(core_halted[2]), .cycle_count(cyc2), .out_r0(c2_r0), .out_r1(c2_r1));
    cpu32 core3 (.clk(clk), .rst(rst), .halted(core_halted[3]), .cycle_count(cyc3), .out_r0(c3_r0), .out_r1(c3_r1));

    // Hardware synchronization barrier: high when all 4 cores have halted
    assign all_halted = &core_halted;

    // Hardware 4-way parallel reduction adder (combinational, 0 extra cycles)
    assign reduced_sum_r0 = c0_r0 + c1_r0 + c2_r0 + c3_r0;

    // Aggregate instructions/cycles executed across all 4 cores
    assign total_core_cycles = cyc0 + cyc1 + cyc2 + cyc3;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            wall_cycles <= 32'd0;
        end else if (!all_halted) begin
            wall_cycles <= wall_cycles + 32'd1;
        end
    end
endmodule

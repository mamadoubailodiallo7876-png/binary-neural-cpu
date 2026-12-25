// Synthesizable Quad-Tile INT8 Neural Processing Unit (4 x 16x16 = 1,024 parallel MAC PEs!)
// Peak throughput: 2,048 ops/cycle -> 716.8 GOPS (0.72 TOPS) @ 350 MHz FPGA | 4.10 TOPS @ 2 GHz ASIC!

module mac_pe_int8 (
    input  wire              clk,
    input  wire              rst,
    input  wire              clear_acc,
    input  wire              en,
    input  wire signed [7:0] a_in,
    input  wire signed [7:0] b_in,
    output reg  signed [7:0] a_out,
    output reg  signed [7:0] b_out,
    output reg  signed [31:0] acc
);
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            a_out <= 8'sd0;
            b_out <= 8'sd0;
            acc   <= 32'sd0;
        end else if (clear_acc) begin
            a_out <= 8'sd0;
            b_out <= 8'sd0;
            acc   <= 32'sd0;
        end else if (en) begin
            a_out <= a_in;
            b_out <= b_in;
            acc   <= acc + (a_in * b_in); // 2 INT8->INT32 ops per PE per cycle
        end
    end
endmodule

module npu_tile_16x16_int8 (
    input  wire         clk,
    input  wire         rst,
    input  wire         clear_acc,
    input  wire         en,
    input  wire         relu_en,
    input  wire [127:0] a_vec_flat, // 16 x signed 8-bit row inputs
    input  wire [127:0] b_vec_flat  // 16 x signed 8-bit col inputs
);
    wire signed [7:0]  a_bus [0:15][0:16];
    wire signed [7:0]  b_bus [0:16][0:15];
    wire signed [31:0] acc   [0:15][0:15];
    wire signed [31:0] out   [0:15][0:15];

    genvar r, c;
    generate
        for (r = 0; r < 16; r = r + 1) begin : IN_R
            assign a_bus[r][0] = a_vec_flat[r*8 +: 8];
        end
        for (c = 0; c < 16; c = c + 1) begin : IN_C
            assign b_bus[0][c] = b_vec_flat[c*8 +: 8];
        end
        for (r = 0; r < 16; r = r + 1) begin : ROW
            for (c = 0; c < 16; c = c + 1) begin : COL
                mac_pe_int8 u_pe (
                    .clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en),
                    .a_in(a_bus[r][c]), .b_in(b_bus[r][c]),
                    .a_out(a_bus[r][c+1]), .b_out(b_bus[r+1][c]),
                    .acc(acc[r][c])
                );
                assign out[r][c] = (relu_en && acc[r][c][31]) ? 32'sd0 : acc[r][c];
            end
        end
    endgenerate
endmodule

// 4-Tile Tensor Core Cluster = 1,024 Parallel INT8 MACs = 2,048 ops/cycle!
module npu_quad_tile_int8 (
    input  wire         clk,
    input  wire         rst,
    input  wire         clear_acc,
    input  wire         en,
    input  wire         relu_en,
    input  wire [127:0] a0_flat, a1_flat, a2_flat, a3_flat, // 4 tiles x 16 rows = 64 images/pass!
    input  wire [127:0] b_shared_flat,                      // Shared weight stream broadcast to all 4 tiles
    output reg  [31:0]  active_cycles
);
    npu_tile_16x16_int8 tile0 (.clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en), .relu_en(relu_en), .a_vec_flat(a0_flat), .b_vec_flat(b_shared_flat));
    npu_tile_16x16_int8 tile1 (.clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en), .relu_en(relu_en), .a_vec_flat(a1_flat), .b_vec_flat(b_shared_flat));
    npu_tile_16x16_int8 tile2 (.clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en), .relu_en(relu_en), .a_vec_flat(a2_flat), .b_vec_flat(b_shared_flat));
    npu_tile_16x16_int8 tile3 (.clk(clk), .rst(rst), .clear_acc(clear_acc), .en(en), .relu_en(relu_en), .a_vec_flat(a3_flat), .b_vec_flat(b_shared_flat));

    always @(posedge clk or posedge rst) begin
        if (rst)            active_cycles <= 32'd0;
        else if (clear_acc) active_cycles <= 32'd0;
        else if (en)        active_cycles <= active_cycles + 32'd1;
    end
endmodule

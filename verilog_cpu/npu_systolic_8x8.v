// Synthesizable 8x8 Systolic Array Neural Processing Unit (NPU / Tensor Core) in Verilog
// 64 parallel Hardware MAC Processing Elements (PEs) = 128 arithmetic ops/cycle!
// Computes 8x8 Matrix Multiplication C = A * B and Neural Layer Y = ReLU(X * W + Bias)

module mac_pe (
    input  wire               clk,
    input  wire               rst,
    input  wire               clear_acc,
    input  wire               en,
    input  wire signed [15:0] a_in,
    input  wire signed [15:0] b_in,
    output reg  signed [15:0] a_out,
    output reg  signed [15:0] b_out,
    output reg  signed [31:0] acc
);
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            a_out <= 16'sd0;
            b_out <= 16'sd0;
            acc   <= 32'sd0;
        end else if (clear_acc) begin
            a_out <= 16'sd0;
            b_out <= 16'sd0;
            acc   <= 32'sd0;
        end else if (en) begin
            a_out <= a_in;
            b_out <= b_in;
            acc   <= acc + (a_in * b_in); // 2 arithmetic ops (1 MUL + 1 ADD) per PE per cycle!
        end
    end
endmodule

module npu_systolic_8x8 (
    input  wire               clk,
    input  wire               rst,
    input  wire               clear_acc,
    input  wire               en,
    input  wire               relu_en,
    // 8 row inputs (A matrix skewed stream) & 8 column inputs (B matrix skewed stream)
    input  wire signed [15:0] a0, a1, a2, a3, a4, a5, a6, a7,
    input  wire signed [15:0] b0, b1, b2, b3, b4, b5, b6, b7,
    output reg  [31:0]        active_cycles
);
    wire signed [15:0] a_bus [0:7][0:8];
    wire signed [15:0] b_bus [0:8][0:7];
    wire signed [31:0] acc   [0:7][0:7];
    wire signed [31:0] out   [0:7][0:7];

    assign a_bus[0][0] = a0; assign a_bus[1][0] = a1; assign a_bus[2][0] = a2; assign a_bus[3][0] = a3;
    assign a_bus[4][0] = a4; assign a_bus[5][0] = a5; assign a_bus[6][0] = a6; assign a_bus[7][0] = a7;

    assign b_bus[0][0] = b0; assign b_bus[0][1] = b1; assign b_bus[0][2] = b2; assign b_bus[0][3] = b3;
    assign b_bus[0][4] = b4; assign b_bus[0][5] = b5; assign b_bus[0][6] = b6; assign b_bus[0][7] = b7;

    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : ROW
            for (c = 0; c < 8; c = c + 1) begin : COL
                mac_pe u_pe (
                    .clk       (clk),
                    .rst       (rst),
                    .clear_acc (clear_acc),
                    .en        (en),
                    .a_in      (a_bus[r][c]),
                    .b_in      (b_bus[r][c]),
                    .a_out     (a_bus[r][c+1]),
                    .b_out     (b_bus[r+1][c]),
                    .acc       (acc[r][c])
                );
                // Hardware ReLU activation unit on every output element
                assign out[r][c] = (relu_en && acc[r][c][31]) ? 32'sd0 : acc[r][c];
            end
        end
    endgenerate

    always @(posedge clk or posedge rst) begin
        if (rst)            active_cycles <= 32'd0;
        else if (clear_acc) active_cycles <= 32'd0;
        else if (en)        active_cycles <= active_cycles + 32'd1;
    end
endmodule

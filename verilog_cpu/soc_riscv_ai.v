// Ultimate Unified Standard RISC-V RV32IMF + Quad-Tile 1,024-MAC INT8 NPU + VGA AI SoC
// Official RISC-V RV32IMF CPU (Integer + MUL/DIV/REM + IEEE-754 FP32 FPU) driving:
//   - MMIO UART TX             : 0x1000_0000
//   - MMIO Quad-Tile NPU + DMA : 0x2000_0000 (K_DIM), 0x04 (RELU), 0x08 (START),
//                                0x0C (STATUS), 0x10 (TILE_SEL), 0x14 (ARGMAX)
//   - MMIO Hardware VGA 16x16  : 0x2000_0018 (FB_DIGIT)

module soc_riscv_ai (
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] total_cycles,
    output wire [31:0] x10_a0,
    output wire [31:0] f10_fa0,
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte,
    output wire        vga_hsync,
    output wire        vga_vsync,
    output wire [3:0]  vga_r,
    output wire [3:0]  vga_g,
    output wire [3:0]  vga_b
);
    localparam OP_LUI      = 7'b0110111;
    localparam OP_AUIPC    = 7'b0010111;
    localparam OP_JAL      = 7'b1101111;
    localparam OP_JALR     = 7'b1100111;
    localparam OP_BRANCH   = 7'b1100011;
    localparam OP_LOAD     = 7'b0000011;
    localparam OP_STORE    = 7'b0100011;
    localparam OP_OPIMM    = 7'b0010011;
    localparam OP_OP       = 7'b0110011;
    localparam OP_LOAD_FP  = 7'b0000111;
    localparam OP_STORE_FP = 7'b0100111;
    localparam OP_OP_FP    = 7'b1010011;
    localparam OP_SYSTEM   = 7'b1110011;

    // RISC-V Memories & Registers
    reg [31:0] imem  [0:1023];
    reg [31:0] dmem  [0:1023];
    reg [31:0] regs  [0:31];
    reg [31:0] fregs [0:31];
    reg [31:0] pc;

    assign x10_a0  = regs[10];
    assign f10_fa0 = fregs[10];

    // ---- Quad-Tile 1,024-MAC INT8 NPU + 4-Channel Skewed DMA ----
    reg signed [7:0] sram_A0 [0:15][0:63];
    reg signed [7:0] sram_A1 [0:15][0:63];
    reg signed [7:0] sram_A2 [0:15][0:63];
    reg signed [7:0] sram_A3 [0:15][0:63];
    reg signed [7:0] sram_W  [0:63][0:15];

    reg [7:0]   cfg_k_dim;
    reg         cfg_relu_en;
    reg         dma_active, dma_done, npu_clear;
    reg [7:0]   dma_step;
    reg [5:0]   tile_row_sel;
    reg [127:0] a0_flat, a1_flat, a2_flat, a3_flat, b_shared_flat;
    wire [31:0] npu_active_cycles;

    npu_quad_tile_int8 u_quad_npu (
        .clk(clk), .rst(rst), .clear_acc(npu_clear), .en(dma_active), .relu_en(cfg_relu_en),
        .a0_flat(a0_flat), .a1_flat(a1_flat), .a2_flat(a2_flat), .a3_flat(a3_flat),
        .b_shared_flat(b_shared_flat), .active_cycles(npu_active_cycles)
    );

    integer r_d, c_d;
    always @(*) begin
        a0_flat = 128'd0; a1_flat = 128'd0; a2_flat = 128'd0; a3_flat = 128'd0; b_shared_flat = 128'd0;
        if (dma_active) begin
            for (r_d = 0; r_d < 16; r_d = r_d + 1) begin
                if (dma_step >= r_d && (dma_step - r_d) < cfg_k_dim) begin
                    a0_flat[r_d*8 +: 8] = sram_A0[r_d][dma_step - r_d];
                    a1_flat[r_d*8 +: 8] = sram_A1[r_d][dma_step - r_d];
                    a2_flat[r_d*8 +: 8] = sram_A2[r_d][dma_step - r_d];
                    a3_flat[r_d*8 +: 8] = sram_A3[r_d][dma_step - r_d];
                end
            end
            for (c_d = 0; c_d < 16; c_d = c_d + 1) begin
                if (dma_step >= c_d && (dma_step - c_d) < cfg_k_dim)
                    b_shared_flat[c_d*8 +: 8] = sram_W[dma_step - c_d][c_d];
            end
        end
    end

    // 64-Image Hardware Argmax
    wire [1:0] sel_tile = tile_row_sel[5:4];
    wire [3:0] sel_row  = tile_row_sel[3:0];
    reg [31:0] best_cls;
    reg signed [31:0] best_val, cur_val;
    integer c_idx;
    always @(*) begin
        best_cls = 32'd0;
        if (sel_tile == 2'd0)      best_val = u_quad_npu.tile0.out[sel_row][0];
        else if (sel_tile == 2'd1) best_val = u_quad_npu.tile1.out[sel_row][0];
        else if (sel_tile == 2'd2) best_val = u_quad_npu.tile2.out[sel_row][0];
        else                       best_val = u_quad_npu.tile3.out[sel_row][0];
        for (c_idx = 1; c_idx < 16; c_idx = c_idx + 1) begin
            if (sel_tile == 2'd0)      cur_val = u_quad_npu.tile0.out[sel_row][c_idx];
            else if (sel_tile == 2'd1) cur_val = u_quad_npu.tile1.out[sel_row][c_idx];
            else if (sel_tile == 2'd2) cur_val = u_quad_npu.tile2.out[sel_row][c_idx];
            else                       cur_val = u_quad_npu.tile3.out[sel_row][c_idx];
            if (cur_val > best_val) begin best_val = cur_val; best_cls = c_idx; end
        end
    end

    // ---- Hardware VGA Framebuffer ----
    reg       fb_digit_we;
    reg [3:0] fb_digit_val;
    wire      vga_display_en, vga_frame_done;
    vga_framebuffer u_vga (
        .clk(clk), .rst(rst),
        .pixel_we(1'b0), .pixel_xy(8'd0), .pixel_color(4'd0),
        .digit_we(fb_digit_we), .digit_val(fb_digit_val), .clear_pulse(1'b0),
        .hsync(vga_hsync), .vsync(vga_vsync), .display_en(vga_display_en), .frame_done(vga_frame_done),
        .vga_r(vga_r), .vga_g(vga_g), .vga_b(vga_b)
    );

    // ---- RISC-V RV32IMF Decode & Execute ----
    wire [31:0] instr  = imem[pc[11:2]];
    wire [6:0]  opcode = instr[6:0];
    wire [4:0]  rd     = instr[11:7];
    wire [2:0]  funct3 = instr[14:12];
    wire [4:0]  rs1    = instr[19:15];
    wire [4:0]  rs2    = instr[24:20];
    wire [6:0]  funct7 = instr[31:25];

    wire [31:0] r1  = (rs1 == 5'd0) ? 32'd0 : regs[rs1];
    wire [31:0] r2  = (rs2 == 5'd0) ? 32'd0 : regs[rs2];
    wire [31:0] fr1 = fregs[rs1];
    wire [31:0] fr2 = fregs[rs2];

    wire [31:0] imm_i = {{20{instr[31]}}, instr[31:20]};
    wire [31:0] imm_s = {{20{instr[31]}}, instr[31:25], instr[11:7]};
    wire [31:0] imm_b = {{19{instr[31]}}, instr[31], instr[7], instr[30:25], instr[11:8], 1'b0};
    wire [31:0] imm_u = {instr[31:12], 12'd0};
    wire [31:0] imm_j = {{11{instr[31]}}, instr[31], instr[19:12], instr[20], instr[30:21], 1'b0};

    wire is_m_ext = (opcode == OP_OP) && (funct7 == 7'b0000001);
    reg [3:0] alu_op;
    always @(*) begin
        if (opcode == OP_OP || opcode == OP_OPIMM) begin
            case (funct3)
                3'b000: alu_op = (opcode == OP_OP && funct7[5]) ? 4'd1 : 4'd0;
                3'b001: alu_op = 4'd2;
                3'b010: alu_op = 4'd3;
                3'b011: alu_op = 4'd4;
                3'b100: alu_op = 4'd5;
                3'b101: alu_op = funct7[5] ? 4'd7 : 4'd6;
                3'b110: alu_op = 4'd8;
                3'b111: alu_op = 4'd9;
            endcase
        end else alu_op = 4'd0;
    end

    wire [31:0] alu_b = (opcode == OP_OP) ? r2 :
                        (opcode == OP_STORE || opcode == OP_STORE_FP) ? imm_s : imm_i;
    wire [31:0] alu_y, mdu_y;
    wire [31:0] int_exec_y = is_m_ext ? mdu_y : alu_y;
    riscv_rv32i_alu  u_alu (.alu_op(alu_op), .a(r1), .b(alu_b), .y(alu_y));
    riscv_rv32im_mdu u_mdu (.funct3(funct3), .a(r1), .b(r2),    .y(mdu_y));

    wire [1:0]  fpu_op = (funct7 == 7'b0000100) ? 2'd1 : (funct7 == 7'b0001000) ? 2'd2 : 2'd0;
    wire [31:0] fpu_y;
    fpu_ieee754 u_fpu (.op(fpu_op), .a(fr1), .b(fr2), .res(fpu_y));

    reg br_taken;
    always @(*) begin
        case (funct3)
            3'b000: br_taken = (r1 == r2);
            3'b001: br_taken = (r1 != r2);
            3'b100: br_taken = ($signed(r1) <  $signed(r2));
            3'b101: br_taken = ($signed(r1) >= $signed(r2));
            3'b110: br_taken = (r1 <  r2);
            3'b111: br_taken = (r1 >= r2);
            default: br_taken = 1'b0;
        endcase
    end

    wire [31:0] pc_plus4 = pc + 32'd4;
    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 32'd0; halted <= 1'b0; total_cycles <= 32'd0;
            cfg_k_dim <= 8'd64; cfg_relu_en <= 1'b1; tile_row_sel <= 6'd0;
            dma_active <= 1'b0; dma_done <= 1'b0; npu_clear <= 1'b0; dma_step <= 8'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            fb_digit_we <= 1'b0; fb_digit_val <= 4'd0;
            for (i = 0; i < 32; i = i + 1) begin regs[i] <= 32'd0; fregs[i] <= 32'd0; end
        end else if (!halted) begin
            total_cycles  <= total_cycles + 32'd1;
            npu_clear     <= 1'b0;
            uart_tx_valid <= 1'b0;
            fb_digit_we   <= 1'b0;

            if (npu_clear) begin
                dma_active <= 1'b1; dma_step <= 8'd0;
            end else if (dma_active) begin
                if (dma_step == (cfg_k_dim + 8'd29)) begin
                    dma_active <= 1'b0; dma_done <= 1'b1;
                end else dma_step <= dma_step + 8'd1;
            end

            case (opcode)
                OP_LUI:    begin if (rd != 5'd0) regs[rd] <= imm_u; pc <= pc_plus4; end
                OP_AUIPC:  begin if (rd != 5'd0) regs[rd] <= pc + imm_u; pc <= pc_plus4; end
                OP_JAL:    begin if (rd != 5'd0) regs[rd] <= pc_plus4; pc <= pc + imm_j; end
                OP_JALR:   begin if (rd != 5'd0) regs[rd] <= pc_plus4; pc <= (r1 + imm_i) & ~32'd1; end
                OP_BRANCH: begin pc <= br_taken ? (pc + imm_b) : pc_plus4; end
                OP_LOAD: begin
                    if (rd != 5'd0) begin
                        if (alu_y == 32'h2000_000C)      regs[rd] <= {30'd0, dma_done, dma_active};
                        else if (alu_y == 32'h2000_0014) regs[rd] <= best_cls;
                        else                             regs[rd] <= dmem[alu_y[11:2]];
                    end
                    pc <= pc_plus4;
                end
                OP_STORE: begin
                    if (alu_y == 32'h1000_0000)      begin uart_tx_valid <= 1'b1; uart_tx_byte <= r2[7:0]; end
                    else if (alu_y == 32'h2000_0000) cfg_k_dim    <= r2[7:0];
                    else if (alu_y == 32'h2000_0004) cfg_relu_en  <= r2[0];
                    else if (alu_y == 32'h2000_0008) begin npu_clear <= 1'b1; dma_done <= 1'b0; end
                    else if (alu_y == 32'h2000_0010) tile_row_sel <= r2[5:0];
                    else if (alu_y == 32'h2000_0018) begin fb_digit_we <= 1'b1; fb_digit_val <= r2[3:0]; end
                    else                             dmem[alu_y[11:2]] <= r2;
                    pc <= pc_plus4;
                end
                OP_OPIMM, OP_OP: begin if (rd != 5'd0) regs[rd] <= int_exec_y; pc <= pc_plus4; end
                OP_LOAD_FP:  begin fregs[rd] <= dmem[alu_y[11:2]]; pc <= pc_plus4; end
                OP_STORE_FP: begin dmem[alu_y[11:2]] <= fr2; pc <= pc_plus4; end
                OP_OP_FP: begin
                    if (funct7 == 7'b1110000)      begin if (rd != 5'd0) regs[rd] <= fr1; end
                    else if (funct7 == 7'b1111000) fregs[rd] <= r1;
                    else                           fregs[rd] <= fpu_y;
                    pc <= pc_plus4;
                end
                OP_SYSTEM: halted <= 1'b1;
                default:   pc <= pc_plus4;
            endcase
            regs[0] <= 32'd0;
        end
    end
endmodule

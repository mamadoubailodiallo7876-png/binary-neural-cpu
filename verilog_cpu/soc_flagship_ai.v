// Flagship Heterogeneous AI System-on-Chip (soc_flagship_ai.v)
// Unifies ALL hardware accelerators on ONE single 32-bit RISC SoC MMIO bus:
//   - 32-bit Host RISC CPU (Mini-C programmable, 256-word IMEM, DMEM, UART TX)
//   - Quad-Tile 1,024-MAC INT8 NPU Cluster + 4-Channel Skewed DMA (MMIO 0xEE..0xFC)
//   - KV-Cached Autoregressive Mini-LLM Coprocessor (MMIO 0xE8..0xED)
//   - Hardware VGA / Framebuffer 16x16 Controller + 5x7 Digit Blitter (MMIO 0xFD..0xFF)

module soc_flagship_ai (
    input  wire        clk,
    input  wire        rst,
    output reg         cpu_halted,
    output reg  [31:0] total_cycles,
    output wire [31:0] llm_kv_hits,
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte,
    // External VGA pins
    output wire        vga_hsync,
    output wire        vga_vsync,
    output wire        vga_display_en,
    output wire [3:0]  vga_r,
    output wire [3:0]  vga_g,
    output wire [3:0]  vga_b
);
    // CPU Opcodes
    localparam OP_HALT  = 5'd0;
    localparam OP_MOVI  = 5'd1;
    localparam OP_MOV   = 5'd2;
    localparam OP_ADD   = 5'd3;
    localparam OP_ADDI  = 5'd4;
    localparam OP_SUB   = 5'd5;
    localparam OP_LOAD  = 5'd15;
    localparam OP_STORE = 5'd16;
    localparam OP_CMPI  = 5'd18;
    localparam OP_JMP   = 5'd19;
    localparam OP_JZ    = 5'd20;
    localparam OP_JNZ   = 5'd21;

    // Unified MMIO Map (0xE8..0xFF)
    localparam MMIO_LLM_CLEAR   = 8'hE8;
    localparam MMIO_LLM_PUSH    = 8'hE9;
    localparam MMIO_LLM_STEP    = 8'hEA;
    localparam MMIO_LLM_STAT    = 8'hEB; // bit 0 = busy, bit 1 = done
    localparam MMIO_LLM_TOK     = 8'hEC;
    localparam MMIO_LLM_ASCII   = 8'hED;
    localparam MMIO_K_DIM       = 8'hF0;
    localparam MMIO_RELU_EN     = 8'hF1;
    localparam MMIO_START       = 8'hF2;
    localparam MMIO_STATUS      = 8'hF3;
    localparam MMIO_ARGMAX      = 8'hF4;
    localparam MMIO_MAX_VAL     = 8'hF5;
    localparam MMIO_UART_TX     = 8'hF6;
    localparam MMIO_TILE_SEL    = 8'hFC;
    localparam MMIO_FB_PIXEL    = 8'hFD;
    localparam MMIO_FB_DIGIT    = 8'hFE;
    localparam MMIO_FB_CLEAR    = 8'hFF;

    // Host CPU state
    reg [31:0] imem [0:255];
    reg [31:0] dmem [0:231];
    reg [31:0] regs [0:7];
    reg [7:0]  pc;
    reg        zf;

    // ---- 1. Quad-Tile 1,024-MAC INT8 NPU + 4-Channel DMA ----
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

    // ---- 2. KV-Cached Hardware Mini-LLM Coprocessor ----
    reg        llm_start_p, llm_clear_p, llm_done_latched;
    reg  [3:0] llm_seq_len;
    wire       llm_busy, llm_done_pulse;
    wire [3:0] llm_next_tok;
    wire [7:0] llm_next_asc;
    wire [31:0] llm_tok_cycles;

    mini_llm_chip u_llm (
        .clk(clk), .rst(rst), .start(llm_start_p),
        .kv_cache_en(1'b1), .clear_cache(llm_clear_p), .seq_len(llm_seq_len),
        .busy(llm_busy), .done(llm_done_pulse),
        .next_token(llm_next_tok), .next_ascii(llm_next_asc),
        .token_cycles(llm_tok_cycles), .kv_cache_hits(llm_kv_hits)
    );

    // ---- 3. Hardware VGA / Framebuffer Controller ----
    reg       fb_pixel_we, fb_digit_we, fb_clear_p;
    reg [7:0] fb_pixel_xy;
    reg [3:0] fb_pixel_color, fb_digit_val;
    wire      vga_frame_done;

    vga_framebuffer u_vga (
        .clk(clk), .rst(rst),
        .pixel_we(fb_pixel_we), .pixel_xy(fb_pixel_xy), .pixel_color(fb_pixel_color),
        .digit_we(fb_digit_we), .digit_val(fb_digit_val), .clear_pulse(fb_clear_p),
        .hsync(vga_hsync), .vsync(vga_vsync), .display_en(vga_display_en), .frame_done(vga_frame_done),
        .vga_r(vga_r), .vga_g(vga_g), .vga_b(vga_b)
    );

    // ---- 4. Host 32-bit RISC CPU Decode & Execute ----
    wire [31:0] instr      = imem[pc];
    wire [4:0]  opcode     = instr[31:27];
    wire [2:0]  rd         = instr[26:24];
    wire [2:0]  ra         = instr[23:21];
    wire [2:0]  rb         = instr[20:18];
    wire [31:0] imm        = {14'd0, instr[17:0]};
    wire [7:0]  load_addr  = regs[ra][7:0];
    wire [7:0]  store_addr = regs[rb][7:0];

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 8'd0; zf <= 1'b0; cpu_halted <= 1'b0; total_cycles <= 32'd0;
            cfg_k_dim <= 8'd64; cfg_relu_en <= 1'b1; tile_row_sel <= 6'd0;
            dma_active <= 1'b0; dma_done <= 1'b0; npu_clear <= 1'b0; dma_step <= 8'd0;
            llm_start_p <= 1'b0; llm_clear_p <= 1'b0; llm_done_latched <= 1'b0; llm_seq_len <= 4'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            fb_pixel_we <= 1'b0; fb_pixel_xy <= 8'd0; fb_pixel_color <= 4'd0;
            fb_digit_we <= 1'b0; fb_digit_val <= 4'd0; fb_clear_p <= 1'b0;
            for (i = 0; i < 8; i = i + 1) regs[i] <= 32'd0;
        end else begin
            if (!cpu_halted) total_cycles <= total_cycles + 32'd1;

            npu_clear     <= 1'b0;
            llm_start_p   <= 1'b0;
            llm_clear_p   <= 1'b0;
            uart_tx_valid <= 1'b0;
            fb_pixel_we   <= 1'b0;
            fb_digit_we   <= 1'b0;
            fb_clear_p    <= 1'b0;

            if (llm_done_pulse) llm_done_latched <= 1'b1;

            // DMA Engine
            if (npu_clear) begin
                dma_active <= 1'b1; dma_step <= 8'd0;
            end else if (dma_active) begin
                if (dma_step == (cfg_k_dim + 8'd29)) begin
                    dma_active <= 1'b0; dma_done <= 1'b1;
                end else begin
                    dma_step <= dma_step + 8'd1;
                end
            end

            // Host CPU
            if (!cpu_halted) begin
                case (opcode)
                    OP_HALT: cpu_halted <= 1'b1;
                    OP_MOVI: begin regs[rd] <= imm; pc <= pc + 8'd1; end
                    OP_MOV:  begin regs[rd] <= regs[ra]; pc <= pc + 8'd1; end
                    OP_ADD:  begin regs[rd] <= regs[ra] + regs[rb]; pc <= pc + 8'd1; end
                    OP_ADDI: begin regs[rd] <= regs[ra] + imm; pc <= pc + 8'd1; end
                    OP_SUB:  begin regs[rd] <= regs[ra] - regs[rb]; pc <= pc + 8'd1; end
                    OP_CMPI: begin zf <= (regs[ra] == imm); pc <= pc + 8'd1; end
                    OP_JMP:  begin pc <= imm[7:0]; end
                    OP_JZ:   begin pc <= zf ? imm[7:0] : (pc + 8'd1); end
                    OP_JNZ:  begin pc <= (!zf) ? imm[7:0] : (pc + 8'd1); end
                    OP_LOAD: begin
                        if (load_addr == MMIO_STATUS)         regs[rd] <= {30'd0, dma_done, dma_active};
                        else if (load_addr == MMIO_ARGMAX)    regs[rd] <= best_cls;
                        else if (load_addr == MMIO_MAX_VAL)   regs[rd] <= best_val;
                        else if (load_addr == MMIO_LLM_STAT)  regs[rd] <= {30'd0, llm_done_latched, llm_busy};
                        else if (load_addr == MMIO_LLM_TOK)   regs[rd] <= {28'd0, llm_next_tok};
                        else if (load_addr == MMIO_LLM_ASCII) regs[rd] <= {24'd0, llm_next_asc};
                        else                                  regs[rd] <= dmem[load_addr];
                        pc <= pc + 8'd1;
                    end
                    OP_STORE: begin
                        if (store_addr == MMIO_K_DIM)         cfg_k_dim <= regs[ra][7:0];
                        else if (store_addr == MMIO_RELU_EN)  cfg_relu_en <= regs[ra][0];
                        else if (store_addr == MMIO_START)    begin npu_clear <= 1'b1; dma_done <= 1'b0; end
                        else if (store_addr == MMIO_UART_TX)  begin uart_tx_valid <= 1'b1; uart_tx_byte <= regs[ra][7:0]; end
                        else if (store_addr == MMIO_TILE_SEL) tile_row_sel <= regs[ra][5:0];
                        else if (store_addr == MMIO_FB_PIXEL) begin fb_pixel_we <= 1'b1; fb_pixel_xy <= regs[ra][7:0]; fb_pixel_color <= regs[ra][11:8]; end
                        else if (store_addr == MMIO_FB_DIGIT) begin fb_digit_we <= 1'b1; fb_digit_val <= regs[ra][3:0]; end
                        else if (store_addr == MMIO_FB_CLEAR) fb_clear_p <= 1'b1;
                        else if (store_addr == MMIO_LLM_CLEAR) begin
                            llm_clear_p      <= 1'b1;
                            llm_seq_len      <= 4'd0;
                            llm_done_latched <= 1'b0;
                        end else if (store_addr == MMIO_LLM_PUSH) begin
                            u_llm.tok_buf[llm_seq_len[2:0]] <= regs[ra][3:0];
                            llm_seq_len <= llm_seq_len + 4'd1;
                        end else if (store_addr == MMIO_LLM_STEP) begin
                            llm_start_p      <= 1'b1;
                            llm_done_latched <= 1'b0;
                        end else
                            dmem[store_addr] <= regs[ra];
                        pc <= pc + 8'd1;
                    end
                    default: pc <= pc + 8'd1;
                endcase
            end
        end
    end
endmodule

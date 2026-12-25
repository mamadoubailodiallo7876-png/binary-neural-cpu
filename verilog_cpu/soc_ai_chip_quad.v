// Complete Next-Gen Synthesizable AI System-on-Chip (Quad-Tile SoC) in Verilog:
// - 32-bit RISC Host CPU (executes machine code, WFI/IRQ/IRET, Timer, UART TX)
// - 4-Channel Skewed Hardware DMA feeding 64 INT8 images + shared INT8 weights
// - Quad-Tile 1,024-MAC INT8 Systolic Array NPU Cluster (4 x 16x16 = 2,048 ops/cycle peak!)
// - 64-Image Selectable Hardware Argmax Unit (MMIO 0xFC selects tile[1:0], row[3:0])
// - Ready for Hardware VGA/Framebuffer peripheral hooks (MMIO 0xFD..0xFF)

module soc_ai_chip_quad (
    input  wire        clk,
    input  wire        rst,
    output reg         cpu_halted,
    output wire        npu_busy,
    output wire        npu_done,
    output reg  [31:0] total_cycles,
    output wire [31:0] npu_cycles,
    output wire [31:0] cpu_r0,
    output wire [31:0] cpu_r1,
    output wire [31:0] cpu_r2,
    output wire [31:0] npu_argmax_class,
    output wire signed [31:0] npu_argmax_val,
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte,
    // Framebuffer / Graphics MMIO Bus (0xFD..0xFF)
    output reg         fb_pixel_we,
    output reg  [7:0]  fb_pixel_xy,    // {y[3:0], x[3:0]}
    output reg  [3:0]  fb_pixel_color, // 4-bit palette color
    output reg         fb_digit_we,
    output reg  [3:0]  fb_digit_val,   // 0..9 hardware glyph
    output reg         fb_clear_pulse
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
    localparam OP_WFI   = 5'd22;
    localparam OP_IRET  = 5'd23;

    // MMIO Addresses (0xEE..0xFF)
    localparam MMIO_WEIGHT_BANK  = 8'hEE; // 0 = W1 (64x16), 1 = W2 (16x16)
    localparam MMIO_NPU_REQUANT  = 8'hEF; // Hardware INT32>>>shift -> INT8 clamp -> sram_A0..A3 writeback!
    localparam MMIO_K_DIM        = 8'hF0;
    localparam MMIO_RELU_EN      = 8'hF1;
    localparam MMIO_START        = 8'hF2;
    localparam MMIO_STATUS       = 8'hF3; // bit 0 = busy, bit 1 = done
    localparam MMIO_ARGMAX       = 8'hF4; // Argmax class of selected image (0..63)
    localparam MMIO_MAX_VAL      = 8'hF5; // Argmax score of selected image
    localparam MMIO_UART_TX      = 8'hF6;
    localparam MMIO_IRQ_VEC      = 8'hF7;
    localparam MMIO_IRQ_EN       = 8'hF8;
    localparam MMIO_TIMER_PERIOD = 8'hF9;
    localparam MMIO_TIMER_EN     = 8'hFA;
    localparam MMIO_IRQ_CAUSE    = 8'hFB; // 1 = NPU_DONE, 2 = TIMER_TICK
    localparam MMIO_TILE_SEL     = 8'hFC; // 6-bit index {tile[1:0], row[3:0]} (0..63)
    localparam MMIO_FB_PIXEL     = 8'hFD; // {color[3:0], y[3:0], x[3:0]} in bits [11:0]
    localparam MMIO_FB_DIGIT     = 8'hFE; // Draw 5x7 digit glyph (0..9) onto framebuffer
    localparam MMIO_FB_CLEAR     = 8'hFF; // Clear framebuffer

    // Host CPU memories & registers
    reg [31:0] imem [0:255];
    reg [31:0] dmem [0:239];
    reg [31:0] regs [0:7];
    reg [7:0]  pc;
    reg [7:0]  epc;
    reg [7:0]  irq_vec;
    reg        irq_en;
    reg        npu_irq_pend;
    reg        tmr_irq_pend;
    reg [1:0]  irq_cause;
    reg        in_irq;
    reg        cpu_sleeping;
    reg [15:0] timer_period;
    reg [15:0] timer_cnt;
    reg        timer_en;
    reg        zf;
    reg [5:0]  tile_row_sel; // {tile[1:0], row[3:0]}
    reg        cfg_wbank;    // 0 = sram_W (Layer 1), 1 = sram_W2 (Layer 2)

    assign cpu_r0 = regs[0];
    assign cpu_r1 = regs[1];
    assign cpu_r2 = regs[2];

    // 4-Channel On-Chip INT8 SRAM buffers for Quad-Tile DMA (64 images x 64 features + Dual Weight Banks)
    reg signed [7:0] sram_A0 [0:15][0:63];
    reg signed [7:0] sram_A1 [0:15][0:63];
    reg signed [7:0] sram_A2 [0:15][0:63];
    reg signed [7:0] sram_A3 [0:15][0:63];
    reg signed [7:0] sram_W  [0:63][0:15];
    reg signed [7:0] sram_W2 [0:15][0:15];

    // MMIO Control Registers & 4-Channel DMA FSM
    reg [7:0]   cfg_k_dim;
    reg         cfg_relu_en;
    reg         dma_active;
    reg         dma_done;
    reg         npu_clear;
    reg [7:0]   dma_step;
    reg [127:0] a0_flat, a1_flat, a2_flat, a3_flat;
    reg [127:0] b_shared_flat;
    wire [31:0] npu_active_cycles;

    assign npu_busy   = dma_active;
    assign npu_done   = dma_done;
    assign npu_cycles = npu_active_cycles;

    // Instantiate the Quad-Tile 1,024-MAC INT8 NPU Cluster!
    npu_quad_tile_int8 u_quad_npu (
        .clk           (clk),
        .rst           (rst),
        .clear_acc     (npu_clear),
        .en            (dma_active),
        .relu_en       (cfg_relu_en),
        .a0_flat       (a0_flat),
        .a1_flat       (a1_flat),
        .a2_flat       (a2_flat),
        .a3_flat       (a3_flat),
        .b_shared_flat (b_shared_flat),
        .active_cycles (npu_active_cycles)
    );

    // 64-Image Selectable Hardware Argmax Unit (reads selected tile & row across 16 classes)
    wire [1:0] sel_tile = tile_row_sel[5:4];
    wire [3:0] sel_row  = tile_row_sel[3:0];

    reg [31:0]        best_cls;
    reg signed [31:0] best_val;
    reg signed [31:0] cur_val;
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

            if (cur_val > best_val) begin
                best_val = cur_val;
                best_cls = c_idx;
            end
        end
    end
    assign npu_argmax_class = best_cls;
    assign npu_argmax_val   = best_val;

    // Combinational 4-Channel Skewed DMA Feed
    integer r_d, c_d;
    always @(*) begin
        a0_flat       = 128'd0;
        a1_flat       = 128'd0;
        a2_flat       = 128'd0;
        a3_flat       = 128'd0;
        b_shared_flat = 128'd0;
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
                if (dma_step >= c_d && (dma_step - c_d) < cfg_k_dim) begin
                    if (cfg_wbank == 1'b0)
                        b_shared_flat[c_d*8 +: 8] = sram_W[dma_step - c_d][c_d];
                    else
                        b_shared_flat[c_d*8 +: 8] = sram_W2[dma_step - c_d][c_d];
                end
            end
        end
    end

    // Hardware INT32 -> INT8 Re-Quantizer (arithmetic shift right + clamp [-127, 127])
    function signed [7:0] requant_i8;
        input signed [31:0] v;
        input [4:0] sh;
        reg signed [31:0] shifted;
        begin
            shifted = v >>> sh;
            if (shifted > 32'sd127)       requant_i8 = 8'sd127;
            else if (shifted < -32'sd127) requant_i8 = -8'sd127;
            else                          requant_i8 = shifted[7:0];
        end
    endfunction

    // CPU Decode
    wire [31:0] instr      = imem[pc];
    wire [4:0]  opcode     = instr[31:27];
    wire [2:0]  rd         = instr[26:24];
    wire [2:0]  ra         = instr[23:21];
    wire [2:0]  rb         = instr[20:18];
    wire [31:0] imm        = {14'd0, instr[17:0]};
    wire [7:0]  load_addr  = regs[ra][7:0];
    wire [7:0]  store_addr = regs[rb][7:0];

    integer i, rq_r, rq_c;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 8'd0; epc <= 8'd0; irq_vec <= 8'd0;
            irq_en <= 1'b0; npu_irq_pend <= 1'b0; tmr_irq_pend <= 1'b0;
            irq_cause <= 2'd0; in_irq <= 1'b0; cpu_sleeping <= 1'b0;
            timer_period <= 16'd0; timer_cnt <= 16'd0; timer_en <= 1'b0;
            tile_row_sel <= 6'd0; cfg_wbank <= 1'b0;
            zf <= 1'b0; cpu_halted <= 1'b0; total_cycles <= 32'd0;
            cfg_k_dim <= 8'd64; cfg_relu_en <= 1'b1;
            dma_active <= 1'b0; dma_done <= 1'b0; npu_clear <= 1'b0; dma_step <= 8'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            fb_pixel_we <= 1'b0; fb_pixel_xy <= 8'd0; fb_pixel_color <= 4'd0;
            fb_digit_we <= 1'b0; fb_digit_val <= 4'd0; fb_clear_pulse <= 1'b0;
            for (i = 0; i < 8; i = i + 1) regs[i] <= 32'd0;
        end else begin
            if (!cpu_halted) total_cycles <= total_cycles + 32'd1;

            // Default single-cycle pulses off
            npu_clear      <= 1'b0;
            uart_tx_valid  <= 1'b0;
            fb_pixel_we    <= 1'b0;
            fb_digit_we    <= 1'b0;
            fb_clear_pulse <= 1'b0;

            // ---- Programmable Periodic Hardware Timer ----
            if (timer_en && timer_period != 16'd0 && !cpu_halted) begin
                if (timer_cnt + 16'd1 >= timer_period) begin
                    timer_cnt <= 16'd0;
                    if (irq_en) tmr_irq_pend <= 1'b1;
                end else begin
                    timer_cnt <= timer_cnt + 16'd1;
                end
            end

            // ---- 4-Channel DMA + Quad-Tile NPU autonomous engine ----
            if (npu_clear) begin
                dma_active <= 1'b1;
                dma_step   <= 8'd0;
            end else if (dma_active) begin
                if (dma_step == (cfg_k_dim + 8'd29)) begin
                    dma_active <= 1'b0;
                    dma_done   <= 1'b1;
                    if (irq_en) npu_irq_pend <= 1'b1;
                end else begin
                    dma_step <= dma_step + 8'd1;
                end
            end

            // ---- Host 32-bit CPU execution + Multi-Source Hardware IRQ ----
            if (!cpu_halted) begin
                if (irq_en && !in_irq && (npu_irq_pend || tmr_irq_pend)) begin
                    epc          <= pc;
                    pc           <= irq_vec;
                    in_irq       <= 1'b1;
                    cpu_sleeping <= 1'b0;
                    if (npu_irq_pend) begin
                        npu_irq_pend <= 1'b0;
                        irq_cause    <= 2'd1;
                    end else begin
                        tmr_irq_pend <= 1'b0;
                        irq_cause    <= 2'd2;
                    end
                end else if (!cpu_sleeping) begin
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
                        OP_WFI:  begin cpu_sleeping <= 1'b1; pc <= pc + 8'd1; end
                        OP_IRET: begin pc <= epc; in_irq <= 1'b0; end
                        OP_LOAD: begin
                            if (load_addr == MMIO_STATUS)
                                regs[rd] <= {30'd0, dma_done, dma_active};
                            else if (load_addr == MMIO_ARGMAX)
                                regs[rd] <= npu_argmax_class;
                            else if (load_addr == MMIO_MAX_VAL)
                                regs[rd] <= npu_argmax_val;
                            else if (load_addr == MMIO_IRQ_CAUSE)
                                regs[rd] <= {30'd0, irq_cause};
                            else
                                regs[rd] <= dmem[load_addr];
                            pc <= pc + 8'd1;
                        end
                        OP_STORE: begin
                            if (store_addr == MMIO_WEIGHT_BANK)
                                cfg_wbank <= regs[ra][0];
                            else if (store_addr == MMIO_NPU_REQUANT) begin
                                for (rq_r = 0; rq_r < 16; rq_r = rq_r + 1) begin
                                    for (rq_c = 0; rq_c < 16; rq_c = rq_c + 1) begin
                                        sram_A0[rq_r][rq_c] <= requant_i8(u_quad_npu.tile0.out[rq_r][rq_c], regs[ra][4:0]);
                                        sram_A1[rq_r][rq_c] <= requant_i8(u_quad_npu.tile1.out[rq_r][rq_c], regs[ra][4:0]);
                                        sram_A2[rq_r][rq_c] <= requant_i8(u_quad_npu.tile2.out[rq_r][rq_c], regs[ra][4:0]);
                                        sram_A3[rq_r][rq_c] <= requant_i8(u_quad_npu.tile3.out[rq_r][rq_c], regs[ra][4:0]);
                                    end
                                end
                            end else if (store_addr == MMIO_K_DIM)
                                cfg_k_dim <= regs[ra][7:0];
                            else if (store_addr == MMIO_RELU_EN)
                                cfg_relu_en <= regs[ra][0];
                            else if (store_addr == MMIO_START) begin
                                npu_clear <= 1'b1;
                                dma_done  <= 1'b0;
                            end else if (store_addr == MMIO_UART_TX) begin
                                uart_tx_valid <= 1'b1;
                                uart_tx_byte  <= regs[ra][7:0];
                            end else if (store_addr == MMIO_IRQ_VEC) begin
                                irq_vec <= regs[ra][7:0];
                            end else if (store_addr == MMIO_IRQ_EN) begin
                                irq_en <= regs[ra][0];
                            end else if (store_addr == MMIO_TIMER_PERIOD) begin
                                timer_period <= regs[ra][15:0];
                                timer_cnt    <= 16'd0;
                            end else if (store_addr == MMIO_TIMER_EN) begin
                                timer_en <= regs[ra][0];
                            end else if (store_addr == MMIO_TILE_SEL) begin
                                tile_row_sel <= regs[ra][5:0];
                            end else if (store_addr == MMIO_FB_PIXEL) begin
                                fb_pixel_we    <= 1'b1;
                                fb_pixel_xy    <= regs[ra][7:0];
                                fb_pixel_color <= regs[ra][11:8];
                            end else if (store_addr == MMIO_FB_DIGIT) begin
                                fb_digit_we  <= 1'b1;
                                fb_digit_val <= regs[ra][3:0];
                            end else if (store_addr == MMIO_FB_CLEAR) begin
                                fb_clear_pulse <= 1'b1;
                            end else
                                dmem[store_addr] <= regs[ra];
                            pc <= pc + 8'd1;
                        end
                        default: pc <= pc + 8'd1;
                    endcase
                end
            end
        end
    end
endmodule

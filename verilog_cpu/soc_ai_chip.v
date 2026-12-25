// Complete Synthesizable AI System-on-Chip (SoC) in Verilog:
// - 32-bit RISC Host CPU (executes machine code, configures NPU over MMIO bus)
// - Hardware MMIO Bus (0xF0..0xF5)
// - Hardware DMA Streamer feeding skewed matrices into the 16x16 Systolic Array NPU (256 MACs)
// - Hardware Argmax Classifier on NPU output row 0
// CPU and NPU run CONCURRENTLY in true heterogeneous SoC parallelism!

module soc_ai_chip (
    input  wire        clk,
    input  wire        rst,
    output reg         cpu_halted,
    output wire        npu_busy,
    output wire        npu_done,
    output reg  [31:0] total_cycles,
    output wire [31:0] cpu_r0,
    output wire [31:0] cpu_r1,
    output wire [31:0] cpu_r2,
    output wire [31:0] npu_argmax_class,
    output wire signed [31:0] npu_argmax_val,
    output reg         uart_tx_valid,
    output reg  [7:0]  uart_tx_byte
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
    localparam OP_WFI   = 5'd22; // Wait For Interrupt (low-power CPU sleep until IRQ!)
    localparam OP_IRET  = 5'd23; // Return from Interrupt (PC <= EPC)

    // MMIO Addresses (CPU accesses NPU, UART & IRQ Controller via LOAD/STORE to 0xF0..0xF8)
    localparam MMIO_K_DIM    = 8'hF0;
    localparam MMIO_RELU_EN  = 8'hF1;
    localparam MMIO_START    = 8'hF2;
    localparam MMIO_STATUS   = 8'hF3; // bit 0 = busy, bit 1 = done
    localparam MMIO_ARGMAX   = 8'hF4;
    localparam MMIO_MAX_VAL  = 8'hF5;
    localparam MMIO_UART_TX      = 8'hF6; // Write ASCII byte to hardware UART TX
    localparam MMIO_IRQ_VEC      = 8'hF7; // Interrupt Service Routine (ISR) address
    localparam MMIO_IRQ_EN       = 8'hF8; // Enable hardware IRQs
    localparam MMIO_TIMER_PERIOD = 8'hF9; // Programmable timer period (in clock cycles)
    localparam MMIO_TIMER_EN     = 8'hFA; // Enable periodic timer IRQ
    localparam MMIO_IRQ_CAUSE    = 8'hFB; // 1 = NPU_DONE, 2 = TIMER_TICK

    // Host CPU memories & registers
    reg [31:0] imem [0:255];
    reg [31:0] dmem [0:239]; // 0x00..0xEF = general RAM; 0xF0..0xFF = MMIO bus!
    reg [31:0] regs [0:7];
    reg [7:0]  pc;
    reg [7:0]  epc;          // Exception PC saved automatically on IRQ
    reg [7:0]  irq_vec;      // ISR entry point
    reg        irq_en;
    reg        npu_irq_pend;
    reg        tmr_irq_pend;
    reg [1:0]  irq_cause;    // 1 = NPU, 2 = TIMER
    reg        in_irq;
    reg        cpu_sleeping;
    reg [15:0] timer_period;
    reg [15:0] timer_cnt;
    reg        timer_en;
    reg        zf;

    assign cpu_r0 = regs[0];
    assign cpu_r1 = regs[1];
    assign cpu_r2 = regs[2];

    // Shared On-Chip SRAM buffers for NPU DMA (Matrix A: 16x64, Matrix W: 64x16)
    reg signed [15:0] sram_A [0:15][0:63];
    reg signed [15:0] sram_W [0:63][0:15];

    // MMIO Control Registers & DMA FSM
    reg [7:0]  cfg_k_dim;
    reg        cfg_relu_en;
    reg        dma_active;
    reg        dma_done;
    reg        npu_clear;
    reg [7:0]  dma_step;
    reg [255:0] a_vec_flat;
    reg [255:0] b_vec_flat;
    wire [31:0] npu_active_cycles;

    assign npu_busy = dma_active;
    assign npu_done = dma_done;

    // Instantiate the 16x16 Systolic Array NPU (256 parallel MAC PEs!)
    npu_systolic_16x16 u_npu (
        .clk           (clk),
        .rst           (rst),
        .clear_acc     (npu_clear),
        .en            (dma_active),
        .relu_en       (cfg_relu_en),
        .a_vec_flat    (a_vec_flat),
        .b_vec_flat    (b_vec_flat),
        .active_cycles (npu_active_cycles)
    );

    // Hardware Argmax Classifier over NPU output row 0 (16 classes)
    reg [31:0]        best_cls;
    reg signed [31:0] best_val;
    integer c_idx;
    always @(*) begin
        best_cls = 32'd0;
        best_val = u_npu.out[0][0];
        for (c_idx = 1; c_idx < 16; c_idx = c_idx + 1) begin
            if (u_npu.out[0][c_idx] > best_val) begin
                best_val = u_npu.out[0][c_idx];
                best_cls = c_idx;
            end
        end
    end
    assign npu_argmax_class = best_cls;
    assign npu_argmax_val   = best_val;

    // Combinational skewed DMA feed for current dma_step
    integer r_d, c_d;
    reg signed [15:0] va_tmp, vb_tmp;
    always @(*) begin
        a_vec_flat = 256'd0;
        b_vec_flat = 256'd0;
        if (dma_active) begin
            for (r_d = 0; r_d < 16; r_d = r_d + 1) begin
                if (dma_step >= r_d && (dma_step - r_d) < cfg_k_dim)
                    va_tmp = sram_A[r_d][dma_step - r_d];
                else
                    va_tmp = 16'sd0;
                a_vec_flat[r_d*16 +: 16] = va_tmp;
            end
            for (c_d = 0; c_d < 16; c_d = c_d + 1) begin
                if (dma_step >= c_d && (dma_step - c_d) < cfg_k_dim)
                    vb_tmp = sram_W[dma_step - c_d][c_d];
                else
                    vb_tmp = 16'sd0;
                b_vec_flat[c_d*16 +: 16] = vb_tmp;
            end
        end
    end

    // CPU Decode
    wire [31:0] instr  = imem[pc];
    wire [4:0]  opcode = instr[31:27];
    wire [2:0]  rd     = instr[26:24];
    wire [2:0]  ra     = instr[23:21];
    wire [2:0]  rb     = instr[20:18];
    wire [31:0] imm    = {14'd0, instr[17:0]};
    wire [7:0]  load_addr  = regs[ra][7:0];
    wire [7:0]  store_addr = regs[rb][7:0];

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            pc <= 8'd0; epc <= 8'd0; irq_vec <= 8'd0;
            irq_en <= 1'b0; npu_irq_pend <= 1'b0; tmr_irq_pend <= 1'b0;
            irq_cause <= 2'd0; in_irq <= 1'b0; cpu_sleeping <= 1'b0;
            timer_period <= 16'd0; timer_cnt <= 16'd0; timer_en <= 1'b0;
            zf <= 1'b0; cpu_halted <= 1'b0; total_cycles <= 32'd0;
            cfg_k_dim <= 8'd16; cfg_relu_en <= 1'b0;
            dma_active <= 1'b0; dma_done <= 1'b0; npu_clear <= 1'b0; dma_step <= 8'd0;
            uart_tx_valid <= 1'b0; uart_tx_byte <= 8'd0;
            for (i = 0; i < 8; i = i + 1) regs[i] <= 32'd0;
        end else begin
            if (!cpu_halted) total_cycles <= total_cycles + 32'd1;

            // Default single-cycle pulses off
            npu_clear     <= 1'b0;
            uart_tx_valid <= 1'b0;

            // ---- Programmable Periodic Hardware Timer ----
            if (timer_en && timer_period != 16'd0 && !cpu_halted) begin
                if (timer_cnt + 16'd1 >= timer_period) begin
                    timer_cnt <= 16'd0;
                    if (irq_en) tmr_irq_pend <= 1'b1;
                end else begin
                    timer_cnt <= timer_cnt + 16'd1;
                end
            end

            // ---- DMA + NPU autonomous engine ----
            if (npu_clear) begin
                dma_active <= 1'b1;
                dma_step   <= 8'd0;
            end else if (dma_active) begin
                if (dma_step == (cfg_k_dim + 8'd29)) begin
                    dma_active <= 1'b0;
                    dma_done   <= 1'b1;
                    if (irq_en) npu_irq_pend <= 1'b1; // Raise hardware NPU_DONE IRQ!
                end else begin
                    dma_step <= dma_step + 8'd1;
                end
            end

            // ---- Host 32-bit CPU execution + Multi-Source Hardware Interrupt Dispatch ----
            if (!cpu_halted) begin
                if (irq_en && !in_irq && (npu_irq_pend || tmr_irq_pend)) begin
                    epc          <= pc;
                    pc           <= irq_vec;
                    in_irq       <= 1'b1;
                    cpu_sleeping <= 1'b0;
                    if (npu_irq_pend) begin
                        npu_irq_pend <= 1'b0;
                        irq_cause    <= 2'd1; // Priority 1: NPU_DONE
                    end else begin
                        tmr_irq_pend <= 1'b0;
                        irq_cause    <= 2'd2; // Priority 2: TIMER_TICK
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
                            if (store_addr == MMIO_K_DIM)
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
                            end else
                                dmem[store_addr] <= regs[ra];
                            pc <= pc + 8'd1;
                        end
                        default: cpu_halted <= 1'b1;
                    endcase
                end
            end
        end
    end
endmodule

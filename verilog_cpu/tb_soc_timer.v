`timescale 1ns/1ps
// Testbench verifying Multi-Source Hardware Interrupts: Periodic Timer Ticks + 16x16 NPU IRQ!
module tb_soc_timer;
    reg clk = 0;
    reg rst = 1;
    wire cpu_halted, npu_busy, npu_done;
    wire [31:0] total_cycles, cpu_r0, cpu_r1, cpu_r2, npu_argmax_class;
    wire signed [31:0] npu_argmax_val;
    wire       uart_tx_valid;
    wire [7:0] uart_tx_byte;

    always #1.43 clk = ~clk; // 350 MHz

    soc_ai_chip dut (
        .clk(clk), .rst(rst),
        .cpu_halted(cpu_halted), .npu_busy(npu_busy), .npu_done(npu_done),
        .total_cycles(total_cycles),
        .cpu_r0(cpu_r0), .cpu_r1(cpu_r1), .cpu_r2(cpu_r2),
        .npu_argmax_class(npu_argmax_class), .npu_argmax_val(npu_argmax_val),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte)
    );

    reg [15:0] flat_A [0:1023];
    reg [15:0] flat_W [0:1023];
    integer r, c, k;

    always @(posedge clk) begin
        if (!rst && uart_tx_valid) $write("%c", uart_tx_byte);
    end

    initial begin
        $readmemh("timer_irq_firmware.hex", dut.imem);
        $readmemh("soc_inputs.hex",         flat_A);
        $readmemh("soc_weights.hex",        flat_W);

        // Load noisy digit #7 (row 7) into row 0
        for (k = 0; k < 64; k = k + 1)
            dut.sram_A[0][k] = $signed(flat_A[7 * 64 + k]);
        for (r = 1; r < 16; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                dut.sram_A[r][k] = $signed(flat_A[r * 64 + k]);
        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                dut.sram_W[k][c] = $signed(flat_W[k * 16 + c]);

        $display("--- SORTIE UART MULTI-IRQ (TIMER PÉRIODIQUE + NPU 16x16) ---");
        rst = 1; #6; rst = 0;
        wait (cpu_halted == 1'b1);
        #5;
        $display("------------------------------------------------------------");
        $display("Ticks Timer reçus (R2) = %0d | Chiffre NPU (R0) = %0d (attendu 7) | Cycles = %0d",
                 cpu_r2, cpu_r0, total_cycles);
        if (cpu_r0 == 32'd7 && cpu_r2 >= 32'd2)
            $display("=== VERDICT MULTI-IRQ TIMER + NPU : PASS ===");
        else
            $display("=== VERDICT MULTI-IRQ TIMER + NPU : FAIL ===");
        $finish;
    end
endmodule

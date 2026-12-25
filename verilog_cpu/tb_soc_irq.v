`timescale 1ns/1ps
// Hardware Testbench verifying WFI low-power sleep -> NPU_DONE Hardware IRQ -> ISR -> IRET resume!
module tb_soc_irq;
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
    integer r, c, k, sleep_cycles;

    always @(posedge clk) begin
        if (!rst && uart_tx_valid) $write("%c", uart_tx_byte);
        if (!rst && dut.cpu_sleeping && !cpu_halted) sleep_cycles = sleep_cycles + 1;
    end

    initial begin
        sleep_cycles = 0;
        $readmemh("irq_firmware.hex", dut.imem);
        $readmemh("soc_inputs.hex",   flat_A);
        $readmemh("soc_weights.hex",  flat_W);

        // Load noisy digit #9 (row 9) into row 0
        for (k = 0; k < 64; k = k + 1)
            dut.sram_A[0][k] = $signed(flat_A[9 * 64 + k]);
        for (r = 1; r < 16; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                dut.sram_A[r][k] = $signed(flat_A[r * 64 + k]);
        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                dut.sram_W[k][c] = $signed(flat_W[k * 16 + c]);

        $display("--- SORTIE UART DU SoC EN MODE INTERRUPTION MATÉRIELLE (WFI -> IRQ -> IRET) ---");
        rst = 1; #6; rst = 0;
        wait (cpu_halted == 1'b1);
        #5;
        $display("-------------------------------------------------------------------------------");
        $display("Cycles en veille WFI : %0d | Classe R0 = %0d (attendu 9) | Reprise IRET R2 = %0d (attendu 777)",
                 sleep_cycles, cpu_r0, cpu_r2);
        if (cpu_r0 == 32'd9 && cpu_r2 == 32'd777 && sleep_cycles > 50)
            $display("=== VERDICT INTERRUPTIONS MATÉRIELLES (WFI/IRQ/IRET) : PASS ===");
        else
            $display("=== VERDICT INTERRUPTIONS MATÉRIELLES (WFI/IRQ/IRET) : FAIL ===");
        $finish;
    end
endmodule

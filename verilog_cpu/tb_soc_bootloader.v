`timescale 1ns/1ps
// Boots the AI SoC from compiled bootloader.hex and captures real Hardware UART TX console output!
module tb_soc_bootloader;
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
    integer r, c, k, uart_bytes;

    // Live Hardware UART RX Monitor (prints every byte transmitted by the SoC!)
    always @(posedge clk) begin
        if (!rst && uart_tx_valid) begin
            $write("%c", uart_tx_byte);
            uart_bytes = uart_bytes + 1;
        end
    end

    initial begin
        uart_bytes = 0;
        $readmemh("bootloader.hex",  dut.imem);
        $readmemh("soc_inputs.hex",  flat_A);
        $readmemh("soc_weights.hex", flat_W);

        // Put noisy digit #5 (row 5 of soc_inputs.hex) into row 0 so the SoC classifies digit 5!
        for (k = 0; k < 64; k = k + 1)
            dut.sram_A[0][k] = $signed(flat_A[5 * 64 + k]);
        for (r = 1; r < 16; r = r + 1)
            for (k = 0; k < 64; k = k + 1)
                dut.sram_A[r][k] = $signed(flat_A[r * 64 + k]);

        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1)
                dut.sram_W[k][c] = $signed(flat_W[k * 16 + c]);

        $display("--- SORTIE CONSOLE SÉRIE UART MATÉRIELLE DU SoC ---");
        rst = 1; #6; rst = 0;
        wait (cpu_halted == 1'b1);
        #5;
        $display("---------------------------------------------------");
        $display("Octets UART émis : %0d | Classe R0 = %0d (attendu 5) | Cycles = %0d (%0d ns @ 350 MHz)",
                 uart_bytes, cpu_r0, total_cycles, (total_cycles * 1000) / 350);
        if (cpu_r0 == 32'd5 && uart_bytes >= 60)
            $display("=== VERDICT BOOTLOADER UART + NPU : PASS ===");
        else
            $display("=== VERDICT BOOTLOADER UART + NPU : FAIL ===");
        $finish;
    end
endmodule

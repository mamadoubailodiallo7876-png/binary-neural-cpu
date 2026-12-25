`timescale 1ns/1ps
// Testbench: Dual-Core RISC-V RV32IM SMP running fib(10)=55 on Core 0 and primes<=100 + 10! on Core 1 IN PARALLEL!
module tb_dual_core_riscv_smp;
    reg clk = 0, rst = 1;
    wire both_halted;
    wire [31:0] total_cycles, c0_a0, c0_a1, c1_a0, c1_a1, c0_cycles, c1_cycles;
    real speedup;

    always #1.43 clk = ~clk; // 350 MHz

    dual_core_riscv_smp dut (
        .clk(clk), .rst(rst), .both_halted(both_halted), .total_cycles(total_cycles),
        .c0_a0(c0_a0), .c0_a1(c0_a1), .c1_a0(c1_a0), .c1_a1(c1_a1),
        .c0_cycles(c0_cycles), .c1_cycles(c1_cycles)
    );

    initial begin
        // Core 0 runs recursive Fibonacci (rv32i_fib.hex), Core 1 runs Primes + 10! (rv32im_math.hex) simultaneously!
        $readmemh("rv32i_fib.hex",   dut.core0.imem);
        $readmemh("rv32im_math.hex", dut.core1.imem);

        #4; rst = 0;
        wait(both_halted == 1'b1);
        #5;

        speedup = (1.0 * (c0_cycles + c1_cycles)) / total_cycles;
        $display("=== TEST DUAL-CORE RISC-V RV32IM SMP (EXÉCUTION PARALLÈLE RÉELLE) ===");
        $display("  Core 0 (fib(10)=%0d, a1=%0d)        : %0d cycles", c0_a0, c0_a1, c0_cycles);
        $display("  Core 1 (primes=%0d, 10!=%0d) : %0d cycles", c1_a0, c1_a1, c1_cycles);
        $display("  Cycles SMP parallèles : %0d (vs %0d séquentiel) -> Accélération = %.2fx !",
                 total_cycles, c0_cycles + c1_cycles, speedup);
        $display("=== VERDICT DUAL-CORE RISC-V RV32IM SMP : %s ===",
                 (c0_a0 == 32'd55 && c0_a1 == 32'd36 && c1_a0 == 32'd25 &&
                  c1_a1 == 32'd3628800 && speedup >= 1.95) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

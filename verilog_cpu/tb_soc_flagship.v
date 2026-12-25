`timescale 1ns/1ps
// Testbench: Flagship Heterogeneous AI SoC running Multimodal Vision (1024-MAC NPU + VGA)
// + Autoregressive Language Generation (KV-Cached Mini-LLM + UART) from a SINGLE Mini-C program!
module tb_soc_flagship;
    reg clk = 0, rst = 1;
    wire cpu_halted, uart_tx_valid, vga_hsync, vga_vsync, vga_display_en;
    wire [31:0] total_cycles, llm_kv_hits;
    wire [7:0]  uart_tx_byte;
    wire [3:0]  vga_r, vga_g, vga_b;

    always #1.43 clk = ~clk; // 350 MHz FPGA clock

    soc_flagship_ai dut (
        .clk(clk), .rst(rst), .cpu_halted(cpu_halted),
        .total_cycles(total_cycles), .llm_kv_hits(llm_kv_hits),
        .uart_tx_valid(uart_tx_valid), .uart_tx_byte(uart_tx_byte),
        .vga_hsync(vga_hsync), .vga_vsync(vga_vsync), .vga_display_en(vga_display_en),
        .vga_r(vga_r), .vga_g(vga_g), .vga_b(vga_b)
    );

    // Vision data
    reg [15:0] flat_A [0:1023];
    reg [15:0] flat_W [0:1023];
    reg [15:0] labels [0:15];
    // Mini-LLM weights (768 bytes)
    reg [7:0] h_etok [0:127]; reg [7:0] h_epos [0:63];
    reg [7:0] h_wq   [0:63];  reg [7:0] h_wk   [0:63]; reg [7:0] h_wv [0:63];
    reg [7:0] h_ff1  [0:127]; reg [7:0] h_ff2  [0:127]; reg [7:0] h_lm [0:127];

    // Capture UART string for exact verification
    reg [7:0] uart_log [0:63];
    integer uart_len, i, k, r, c, tile;
    reg signed [15:0] w16;

    always @(posedge clk) begin
        if (uart_tx_valid) begin
            uart_log[uart_len] = uart_tx_byte;
            uart_len = uart_len + 1;
            $write("%c", uart_tx_byte);
        end
    end

    initial begin
        uart_len = 0;
        $readmemh("llm_soc_app.hex", dut.imem);
        $readmemh("soc_inputs.hex",  flat_A);
        $readmemh("soc_weights.hex", flat_W);
        $readmemh("soc_labels.hex",  labels);

        $readmemh("llm_etok.hex", h_etok); $readmemh("llm_epos.hex", h_epos);
        $readmemh("llm_wq.hex",   h_wq);   $readmemh("llm_wk.hex",   h_wk);
        $readmemh("llm_wv.hex",   h_wv);   $readmemh("llm_wff1.hex", h_ff1);
        $readmemh("llm_wff2.hex", h_ff2);  $readmemh("llm_wlm.hex",  h_lm);

        // Load NPU SRAMs
        for (k = 0; k < 64; k = k + 1)
            for (c = 0; c < 16; c = c + 1) begin
                w16 = $signed(flat_W[k * 16 + c]) >>> 1;
                if (w16 > 127)       dut.sram_W[k][c] = 8'sd127;
                else if (w16 < -127) dut.sram_W[k][c] = -8'sd127;
                else                 dut.sram_W[k][c] = w16[7:0];
            end
        for (tile = 0; tile < 4; tile = tile + 1)
            for (r = 0; r < 16; r = r + 1)
                for (k = 0; k < 64; k = k + 1) begin
                    if (tile == 0)      dut.sram_A0[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 1) dut.sram_A1[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else if (tile == 2) dut.sram_A2[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                    else                dut.sram_A3[r][k] = flat_A[((r + tile * 3) % 16) * 64 + k][7:0];
                end

        // Load Mini-LLM SRAMs
        for (i = 0; i < 128; i = i + 1) begin
            dut.u_llm.E_tok[i] = h_etok[i]; dut.u_llm.W_ff1[i] = h_ff1[i];
            dut.u_llm.W_ff2[i] = h_ff2[i];  dut.u_llm.W_lm[i]  = h_lm[i];
        end
        for (i = 0; i < 64; i = i + 1) begin
            dut.u_llm.E_pos[i] = h_epos[i]; dut.u_llm.W_q[i] = h_wq[i];
            dut.u_llm.W_k[i]   = h_wk[i];   dut.u_llm.W_v[i] = h_wv[i];
        end

        $display("=== TEST SOC FLAGSHIP MULTIMODAL (CPU + NPU 1024-MAC + MINI-LLM KV-CACHE + VGA) ===");
        $write("  [UART TX] ");
        #4; rst = 0;
        wait(cpu_halted == 1'b1);
        #5;

        // Expected UART output: "V=0 AI SOC!\nNPU AI!\n" (20 bytes)
        $display("  Cycles totaux (Vision 1024-MAC + VGA + 2 prompts LLM KV-Cache) : %0d cycles (%0d ns @ 350 MHz)",
                 total_cycles, (total_cycles * 1000) / 350);
        $display("  Vision DMEM[0] : %0d (attendu %0d) | KV-Cache hits : %0d | UART octets : %0d/20",
                 dut.dmem[0], labels[0], llm_kv_hits, uart_len);
        $display("=== VERDICT SOC FLAGSHIP MULTIMODAL (VISION + LLM + VGA) : %s ===",
                 (dut.dmem[0] == labels[0] && uart_len == 20 &&
                  uart_log[7] == "S" && uart_log[8] == "O" && uart_log[9] == "C" &&
                  uart_log[16] == "A" && uart_log[17] == "I" && llm_kv_hits == 36) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

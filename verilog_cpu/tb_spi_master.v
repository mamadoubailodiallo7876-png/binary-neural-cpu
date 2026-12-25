`timescale 1ns/1ps
// Testbench: Synthesizable Hardware SPI Master Controller (Mode 0) connected to a simulated SPI Slave Device!
// Verifies full-duplex 8-bit MSB-first transfers across 4 bytes (including 0xA5, 0x3C, 0xFF, 0x01).
module tb_spi_master;
    reg        clk = 0, rst = 1, start = 0;
    reg  [7:0] tx_data = 8'd0;
    wire [7:0] rx_data;
    wire       busy, done, spi_cs_n, spi_sclk, spi_mosi;
    reg        spi_miso = 1'b0;

    always #1.43 clk = ~clk;

    spi_master dut (
        .clk(clk), .rst(rst), .start(start),
        .tx_data(tx_data), .clk_div(4'd2),
        .rx_data(rx_data), .busy(busy), .done(done),
        .spi_cs_n(spi_cs_n), .spi_sclk(spi_sclk),
        .spi_mosi(spi_mosi), .spi_miso(spi_miso)
    );

    // Simulated External SPI Slave (Mode 0: captures MOSI on posedge SCLK, shifts MISO on negedge SCLK)
    reg [7:0] slave_tx_buf [0:3];
    reg [7:0] slave_rx_buf [0:3];
    reg [7:0] slave_sh_tx, slave_sh_rx;
    integer   xfer_idx;

    always @(negedge spi_cs_n) begin
        slave_sh_tx = slave_tx_buf[xfer_idx];
        slave_sh_rx = 8'd0;
        spi_miso    = slave_sh_tx[7];
    end
    always @(posedge spi_sclk) begin
        if (!spi_cs_n)
            slave_sh_rx <= {slave_sh_rx[6:0], spi_mosi};
    end
    always @(negedge spi_sclk) begin
        if (!spi_cs_n) begin
            slave_sh_tx = {slave_sh_tx[6:0], 1'b0};
            spi_miso    = slave_sh_tx[7];
        end
    end
    always @(posedge spi_cs_n) begin
        if (xfer_idx >= 0 && xfer_idx < 4)
            slave_rx_buf[xfer_idx] = slave_sh_rx;
    end

    reg [7:0] master_tx [0:3];
    integer i, ok_cnt;

    initial begin
        master_tx[0] = 8'hA5; slave_tx_buf[0] = 8'h5A;
        master_tx[1] = 8'h3C; slave_tx_buf[1] = 8'hC3;
        master_tx[2] = 8'hFF; slave_tx_buf[2] = 8'h42;
        master_tx[3] = 8'h01; slave_tx_buf[3] = 8'h99;

        xfer_idx = 0; ok_cnt = 0;
        #4; rst = 0;

        for (i = 0; i < 4; i = i + 1) begin
            xfer_idx = i;
            @(negedge clk);
            tx_data = master_tx[i];
            start   = 1'b1;
            @(negedge clk);
            start   = 1'b0;
            wait(done == 1'b1);
            @(negedge clk);
            if (rx_data == slave_tx_buf[i] && slave_rx_buf[i] == master_tx[i])
                ok_cnt = ok_cnt + 1;
        end

        $display("=== TEST CONTRÔLEUR MATÉRIEL SPI MASTER (MODE 0, FULL-DUPLEX 4 FILS) ===");
        $display("  Transferts Full-Duplex MOSI/MISO vérifiés : %0d/4 (0xA5<->0x5A, 0x3C<->0xC3, 0xFF<->0x42, 0x01<->0x99)", ok_cnt);
        $display("=== VERDICT CONTRÔLEUR SPI MASTER : %s ===", (ok_cnt == 4) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

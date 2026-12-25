// Synthesizable Hardware SPI Master Controller (SPI Mode 0: CPOL=0, CPHA=0)
// Connects the SoC to external SPI Flash memories, sensors, displays, or ADC/DACs!
// Full-duplex 8-bit MSB-first shift register with programmable clock divider.

module spi_master (
    input  wire       clk,
    input  wire       rst,
    input  wire       start,       // Pulse to transmit/receive 1 byte
    input  wire [7:0] tx_data,     // Byte to send on MOSI
    input  wire [3:0] clk_div,     // Half-period divider (>= 1)
    output reg  [7:0] rx_data,     // Byte received from MISO
    output reg        busy,
    output reg        done,
    // External 4-wire SPI pins
    output reg        spi_cs_n,    // Active-low Chip Select
    output reg        spi_sclk,    // Serial Clock
    output wire       spi_mosi,    // Master Out Slave In
    input  wire       spi_miso     // Master In Slave Out
);
    reg [7:0] sh_tx;
    reg [7:0] sh_rx;
    reg [3:0] div_cnt;
    reg [3:0] bit_cnt;

    assign spi_mosi = sh_tx[7]; // MSB-first

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            busy     <= 1'b0;
            done     <= 1'b0;
            spi_cs_n <= 1'b1;
            spi_sclk <= 1'b0;
            sh_tx    <= 8'd0;
            sh_rx    <= 8'd0;
            rx_data  <= 8'd0;
            div_cnt  <= 4'd0;
            bit_cnt  <= 4'd0;
        end else begin
            done <= 1'b0;
            if (!busy) begin
                if (start) begin
                    busy     <= 1'b1;
                    spi_cs_n <= 1'b0;
                    spi_sclk <= 1'b0;
                    sh_tx    <= tx_data;
                    sh_rx    <= 8'd0;
                    div_cnt  <= 4'd0;
                    bit_cnt  <= 4'd0;
                end
            end else begin
                if (div_cnt + 4'd1 >= clk_div) begin
                    div_cnt <= 4'd0;
                    if (!spi_sclk) begin
                        // Rising edge of SCLK: sample MISO!
                        spi_sclk <= 1'b1;
                        sh_rx    <= {sh_rx[6:0], spi_miso};
                    end else begin
                        // Falling edge of SCLK: shift MOSI or finish byte!
                        spi_sclk <= 1'b0;
                        if (bit_cnt == 4'd7) begin
                            busy     <= 1'b0;
                            done     <= 1'b1;
                            spi_cs_n <= 1'b1;
                            rx_data  <= sh_rx;
                        end else begin
                            bit_cnt <= bit_cnt + 4'd1;
                            sh_tx   <= {sh_tx[6:0], 1'b0};
                        end
                    end
                end else begin
                    div_cnt <= div_cnt + 4'd1;
                end
            end
        end
    end
endmodule

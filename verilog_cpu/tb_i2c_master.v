`timescale 1ns/1ps
// Testbench: Synthesizable 2-Wire Hardware I2C Master Controller connected to a simulated I2C Slave (Addr 0x50)!
module tb_i2c_master;
    reg        clk = 0, rst = 1, start = 0;
    reg  [6:0] slave_addr = 7'h50;
    reg  [7:0] tx_data = 8'hA7;
    wire       busy, done, ack_ok, scl, sda_out, sda_oe;

    // Open-drain style bus wire
    reg  slave_drive_low = 1'b0;
    wire sda_bus = slave_drive_low ? 1'b0 : (sda_oe ? sda_out : 1'b1);

    always #1.43 clk = ~clk;

    i2c_master dut (
        .clk(clk), .rst(rst), .start(start),
        .slave_addr(slave_addr), .tx_data(tx_data),
        .busy(busy), .done(done), .ack_ok(ack_ok),
        .scl(scl), .sda_out(sda_out), .sda_oe(sda_oe), .sda_in(sda_bus)
    );

    // Simulated I2C Slave Receiver (samples SDA on posedge SCL, ACKs on bit 8 & 17)
    reg [7:0] rx_addr_rw, rx_payload;
    integer   bit_pos;
    reg       in_frame;

    always @(negedge sda_bus) begin
        if (scl) begin
            in_frame = 1'b1;
            bit_pos  = 0;
            rx_addr_rw = 8'd0;
            rx_payload = 8'd0;
        end
    end
    always @(posedge scl) begin
        if (in_frame) begin
            if (bit_pos < 8)
                rx_addr_rw = {rx_addr_rw[6:0], sda_bus};
            else if (bit_pos >= 9 && bit_pos < 17)
                rx_payload = {rx_payload[6:0], sda_bus};
            bit_pos = bit_pos + 1;
        end
    end
    always @(negedge scl) begin
        if (in_frame && (bit_pos == 8 || bit_pos == 17))
            slave_drive_low = 1'b1; // Pull SDA low for ACK!
        else
            slave_drive_low = 1'b0;
    end

    initial begin
        in_frame = 0; bit_pos = 0;
        #4; rst = 0;

        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;
        wait(done == 1'b1);
        @(negedge clk);

        $display("=== TEST CONTRÔLEUR MATÉRIEL I2C MASTER (START -> ADDR 0x50 -> ACK -> DATA 0xA7 -> ACK -> STOP) ===");
        $display("  Adresse reçue par l'esclave : 0x%02X (att. 0x50) | Donnée : 0x%02X (att. 0xA7) | ACK=%0d",
                 rx_addr_rw[7:1], rx_payload, ack_ok);
        $display("=== VERDICT CONTRÔLEUR I2C MASTER : %s ===",
                 (rx_addr_rw[7:1] == 7'h50 && rx_payload == 8'hA7 && ack_ok == 1'b1) ? "PASS" : "FAIL");
        $finish;
    end
endmodule

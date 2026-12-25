// Synthesizable Hardware I2C Master Controller (2-wire SCL / SDA: START -> 7-bit ADDR+W -> ACK -> 8-bit DATA -> ACK -> STOP)
// Connects the SoC to external I2C sensors (IMU, temperature, OLED displays, EEPROMs).

module i2c_master (
    input  wire       clk,
    input  wire       rst,
    input  wire       start,
    input  wire [6:0] slave_addr,  // 7-bit I2C device address
    input  wire [7:0] tx_data,     // 8-bit payload byte
    output reg        busy,
    output reg        done,
    output reg        ack_ok,      // 1 if slave ACKed both address & data
    output reg        scl,         // I2C Serial Clock
    output reg        sda_out,     // Master SDA drive (0 or 1)
    output reg        sda_oe,      // 1 = Master drives SDA, 0 = Master releases SDA to read ACK
    input  wire       sda_in       // Sampled SDA line
);
    localparam S_IDLE  = 3'd0;
    localparam S_START = 3'd1;
    localparam S_ADDR  = 3'd2;
    localparam S_AACK  = 3'd3;
    localparam S_DATA  = 3'd4;
    localparam S_DACK  = 3'd5;
    localparam S_STOP  = 3'd6;

    reg [2:0] state;
    reg [1:0] phase;      // 4-phase I2C bit clock: 0=setup(SCL=0), 1=rise(SCL=1), 2=hold(SCL=1), 3=fall(SCL=0)
    reg [2:0] bit_idx;
    reg [7:0] sh_reg;
    reg [7:0] data_latched;
    reg       addr_ack_ok;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE; phase <= 2'd0; bit_idx <= 3'd0;
            busy <= 1'b0; done <= 1'b0; ack_ok <= 1'b0; addr_ack_ok <= 1'b0;
            scl <= 1'b1; sda_out <= 1'b1; sda_oe <= 1'b1;
            sh_reg <= 8'd0; data_latched <= 8'd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    scl <= 1'b1; sda_out <= 1'b1; sda_oe <= 1'b1;
                    if (start) begin
                        busy         <= 1'b1;
                        sh_reg       <= {slave_addr, 1'b0}; // 7-bit addr + Write(0)
                        data_latched <= tx_data;
                        state        <= S_START;
                        phase        <= 2'd0;
                        addr_ack_ok  <= 1'b0;
                    end
                end

                // START condition: SDA falls while SCL is high, then SCL falls
                S_START: begin
                    case (phase)
                        2'd0: begin scl <= 1'b1; sda_out <= 1'b0; sda_oe <= 1'b1; phase <= 2'd1; end
                        2'd1: begin scl <= 1'b0; phase <= 2'd0; bit_idx <= 3'd7; state <= S_ADDR; end
                        default: phase <= 2'd0;
                    endcase
                end

                // Transmit 8-bit Address + R/W
                S_ADDR: begin
                    sda_oe <= 1'b1;
                    case (phase)
                        2'd0: begin scl <= 1'b0; sda_out <= sh_reg[bit_idx]; phase <= 2'd1; end
                        2'd1: begin scl <= 1'b1; phase <= 2'd2; end
                        2'd2: begin scl <= 1'b0;
                            if (bit_idx == 3'd0) begin state <= S_AACK; phase <= 2'd0; end
                            else begin bit_idx <= bit_idx - 3'd1; phase <= 2'd0; end
                        end
                        default: phase <= 2'd0;
                    endcase
                end

                // Read Slave ACK for Address (ACK = SDA low)
                S_AACK: begin
                    sda_oe <= 1'b0;
                    case (phase)
                        2'd0: begin scl <= 1'b0; phase <= 2'd1; end
                        2'd1: begin scl <= 1'b1; addr_ack_ok <= ~sda_in; phase <= 2'd2; end
                        2'd2: begin scl <= 1'b0; sh_reg <= data_latched; bit_idx <= 3'd7; state <= S_DATA; phase <= 2'd0; end
                        default: phase <= 2'd0;
                    endcase
                end

                // Transmit 8-bit Payload Data
                S_DATA: begin
                    sda_oe <= 1'b1;
                    case (phase)
                        2'd0: begin scl <= 1'b0; sda_out <= sh_reg[bit_idx]; phase <= 2'd1; end
                        2'd1: begin scl <= 1'b1; phase <= 2'd2; end
                        2'd2: begin scl <= 1'b0;
                            if (bit_idx == 3'd0) begin state <= S_DACK; phase <= 2'd0; end
                            else begin bit_idx <= bit_idx - 3'd1; phase <= 2'd0; end
                        end
                        default: phase <= 2'd0;
                    endcase
                end

                // Read Slave ACK for Data
                S_DACK: begin
                    sda_oe <= 1'b0;
                    case (phase)
                        2'd0: begin scl <= 1'b0; phase <= 2'd1; end
                        2'd1: begin scl <= 1'b1; ack_ok <= addr_ack_ok & (~sda_in); phase <= 2'd2; end
                        2'd2: begin scl <= 1'b0; state <= S_STOP; phase <= 2'd0; end
                        default: phase <= 2'd0;
                    endcase
                end

                // STOP condition: SDA rises while SCL is high
                S_STOP: begin
                    sda_oe <= 1'b1;
                    case (phase)
                        2'd0: begin scl <= 1'b0; sda_out <= 1'b0; phase <= 2'd1; end
                        2'd1: begin scl <= 1'b1; sda_out <= 1'b0; phase <= 2'd2; end
                        2'd2: begin scl <= 1'b1; sda_out <= 1'b1; busy <= 1'b0; done <= 1'b1; state <= S_IDLE; phase <= 2'd0; end
                        default: phase <= 2'd0;
                    endcase
                end
            endcase
        end
    end
endmodule

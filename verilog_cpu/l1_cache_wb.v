// Synthesizable Hardware Write-Back L1 Cache Controller (Direct-Mapped, 16 Lines x 4 Words = 256B)
// Features:
//   - 1-cycle Read/Write Hit (stall = 0)
//   - Valid + Dirty + Tag arrays per cache line
//   - Automatic Dirty Line Write-Back FSM (S_WB) + 4-Word Burst Refill FSM (S_REFILL)
//   - Hardware Performance Counters (hit_count, miss_count, wb_count)

module l1_cache_wb (
    input  wire        clk,
    input  wire        rst,
    // CPU-side interface (word-addressed 12-bit = 4096 words = 16 KB main memory space)
    input  wire        cpu_req,
    input  wire        cpu_we,
    input  wire [11:0] cpu_addr,      // {tag[5:0], index[3:0], word_off[1:0]}
    input  wire [31:0] cpu_wdata,
    output reg  [31:0] cpu_rdata,
    output wire        cpu_stall,
    // Main-Memory-side interface (backing DRAM / SRAM)
    output reg         mem_req,
    output reg         mem_we,
    output reg  [11:0] mem_addr,
    output reg  [31:0] mem_wdata,
    input  wire [31:0] mem_rdata,
    // Performance Counters
    output reg  [31:0] hit_count,
    output reg  [31:0] miss_count,
    output reg  [31:0] wb_count
);
    // Cache geometry: 16 lines x 4 words = 64 words (256 bytes)
    reg [31:0] data_ram  [0:63];  // indexed by {line[3:0], word[1:0]}
    reg [5:0]  tag_ram   [0:15];
    reg [15:0] valid_bits;
    reg [15:0] dirty_bits;

    wire [5:0] req_tag  = cpu_addr[11:6];
    wire [3:0] req_idx  = cpu_addr[5:2];
    wire [1:0] req_off  = cpu_addr[1:0];

    wire cache_hit = valid_bits[req_idx] && (tag_ram[req_idx] == req_tag);
    wire line_dirty = valid_bits[req_idx] && dirty_bits[req_idx];

    localparam S_IDLE   = 2'd0;
    localparam S_WB     = 2'd1;
    localparam S_REFILL = 2'd2;
    localparam S_DONE   = 2'd3;

    reg [1:0]  state;
    reg [1:0]  burst_cnt;
    reg [5:0]  saved_tag;
    reg [5:0]  evict_tag;
    reg [3:0]  saved_idx;
    reg [1:0]  saved_off;
    reg        saved_we;
    reg [31:0] saved_wdata;

    // Stall CPU whenever a miss is detected or FSM is busy handling WB/Refill
    assign cpu_stall = (state != S_IDLE) || (cpu_req && !cache_hit);

    integer i;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state      <= S_IDLE;
            burst_cnt  <= 2'd0;
            valid_bits <= 16'd0;
            dirty_bits <= 16'd0;
            cpu_rdata  <= 32'd0;
            mem_req    <= 1'b0;
            mem_we     <= 1'b0;
            mem_addr   <= 12'd0;
            mem_wdata  <= 32'd0;
            hit_count  <= 32'd0;
            miss_count <= 32'd0;
            wb_count   <= 32'd0;
            saved_tag  <= 6'd0;
            evict_tag  <= 6'd0;
            saved_idx  <= 4'd0;
            saved_off  <= 2'd0;
            saved_we   <= 1'b0;
            saved_wdata <= 32'd0;
            for (i = 0; i < 16; i = i + 1) tag_ram[i] <= 6'd0;
        end else begin
            mem_req <= 1'b0;
            mem_we  <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (cpu_req) begin
                        if (cache_hit) begin
                            hit_count <= hit_count + 32'd1;
                            if (cpu_we) begin
                                data_ram[{req_idx, req_off}] <= cpu_wdata;
                                dirty_bits[req_idx]          <= 1'b1;
                            end else begin
                                cpu_rdata <= data_ram[{req_idx, req_off}];
                            end
                        end else begin
                            // Cache Miss! Save request and trigger Write-Back (if dirty) or Refill
                            miss_count  <= miss_count + 32'd1;
                            saved_tag   <= req_tag;
                            evict_tag   <= tag_ram[req_idx];
                            saved_idx   <= req_idx;
                            saved_off   <= req_off;
                            saved_we    <= cpu_we;
                            saved_wdata <= cpu_wdata;
                            burst_cnt   <= 2'd0;
                            if (line_dirty) begin
                                wb_count  <= wb_count + 32'd1;
                                state     <= S_WB;
                                mem_req   <= 1'b1;
                                mem_we    <= 1'b1;
                                mem_addr  <= {tag_ram[req_idx], req_idx, 2'd0};
                                mem_wdata <= data_ram[{req_idx, 2'd0}];
                            end else begin
                                state     <= S_REFILL;
                                mem_req   <= 1'b1;
                                mem_we    <= 1'b0;
                                mem_addr  <= {req_tag, req_idx, 2'd0};
                            end
                        end
                    end
                end

                // Write back 4 dirty words of evicted line to Main Memory
                S_WB: begin
                    if (burst_cnt == 2'd3) begin
                        dirty_bits[saved_idx] <= 1'b0;
                        burst_cnt             <= 2'd0;
                        state                 <= S_REFILL;
                        mem_req               <= 1'b1;
                        mem_we                <= 1'b0;
                        mem_addr              <= {saved_tag, saved_idx, 2'd0};
                    end else begin
                        burst_cnt <= burst_cnt + 2'd1;
                        mem_req   <= 1'b1;
                        mem_we    <= 1'b1;
                        mem_addr  <= {evict_tag, saved_idx, burst_cnt + 2'd1};
                        mem_wdata <= data_ram[{saved_idx, burst_cnt + 2'd1}];
                    end
                end

                // Burst-refill 4 words from Main Memory into cache line
                S_REFILL: begin
                    data_ram[{saved_idx, burst_cnt}] <= mem_rdata;
                    if (burst_cnt == 2'd3) begin
                        tag_ram[saved_idx]    <= saved_tag;
                        valid_bits[saved_idx] <= 1'b1;
                        dirty_bits[saved_idx] <= 1'b0;
                        state                 <= S_DONE;
                    end else begin
                        burst_cnt <= burst_cnt + 2'd1;
                        mem_req   <= 1'b1;
                        mem_we    <= 1'b0;
                        mem_addr  <= {saved_tag, saved_idx, burst_cnt + 2'd1};
                    end
                end

                // Complete original CPU request now that line is resident!
                S_DONE: begin
                    if (saved_we) begin
                        data_ram[{saved_idx, saved_off}] <= saved_wdata;
                        dirty_bits[saved_idx]            <= 1'b1;
                    end else begin
                        cpu_rdata <= data_ram[{saved_idx, saved_off}];
                    end
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule

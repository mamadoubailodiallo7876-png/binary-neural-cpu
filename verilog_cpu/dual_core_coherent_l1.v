// Synthesizable Dual-Core Hardware MESI Snooping Cache Coherency System (2 Private L1 Caches + Shared DRAM)
// Implements authentic MESI states per cache line:
//   2'b00 = I (Invalid)
//   2'b01 = S (Shared)
//   2'b10 = E (Exclusive — clean, only copy)
//   2'b11 = M (Modified  — dirty, only copy, must flush on peer BusRd/BusRdX!)

module mesi_fsm_unit (
    input  wire [1:0] cur_state,
    input  wire       local_rd,
    input  wire       local_wr,
    input  wire       peer_shared,
    input  wire       snoop_bus_rd,
    input  wire       snoop_bus_rdx,
    output reg  [1:0] next_state,
    output reg        do_flush_to_bus,
    output reg        emit_bus_rd,
    output reg        emit_bus_rdx
);
    localparam ST_I = 2'b00, ST_S = 2'b01, ST_E = 2'b10, ST_M = 2'b11;
    always @(*) begin
        next_state      = cur_state;
        do_flush_to_bus = 1'b0;
        emit_bus_rd     = 1'b0;
        emit_bus_rdx    = 1'b0;
        if (snoop_bus_rdx) begin
            if (cur_state == ST_M) do_flush_to_bus = 1'b1;
            next_state = ST_I;
        end else if (snoop_bus_rd) begin
            if (cur_state == ST_M) do_flush_to_bus = 1'b1;
            if (cur_state != ST_I) next_state = ST_S;
        end else if (local_rd) begin
            if (cur_state == ST_I) begin
                emit_bus_rd = 1'b1;
                next_state  = peer_shared ? ST_S : ST_E;
            end
        end else if (local_wr) begin
            if (cur_state == ST_I || cur_state == ST_S) emit_bus_rdx = 1'b1;
            next_state = ST_M;
        end
    end
endmodule

module dual_core_coherent_l1 (
    input  wire        clk,
    input  wire        rst,
    // Core 0 CPU request (1-cycle synchronous transaction via arbiter)
    input  wire        c0_req,
    input  wire        c0_we,
    input  wire [7:0]  c0_addr,   // {tag[3:0], idx[3:0]} -> 256 words shared DRAM, 16 lines per L1
    input  wire [31:0] c0_wdata,
    output reg  [31:0] c0_rdata,
    output reg         c0_ack,
    // Core 1 CPU request
    input  wire        c1_req,
    input  wire        c1_we,
    input  wire [7:0]  c1_addr,
    input  wire [31:0] c1_wdata,
    output reg  [31:0] c1_rdata,
    output reg         c1_ack,
    // Hardware Coherency Telemetry
    output reg  [31:0] snoop_interventions, // Peer M -> S/I flushes (cache-to-cache transfers!)
    output reg  [31:0] snoop_invalidations, // Peer S/E/M -> I invalidations on BusRdX
    output wire [1:0]  c0_state_dbg,
    output wire [1:0]  c1_state_dbg
);
    localparam ST_I = 2'b00;
    localparam ST_S = 2'b01;
    localparam ST_E = 2'b10;
    localparam ST_M = 2'b11;

    // Shared Backing Main DRAM (256 x 32-bit words)
    reg [31:0] dram [0:255];

    // Core 0 Private L1 Cache (16 lines)
    reg [1:0]  c0_st   [0:15];
    reg [3:0]  c0_tag  [0:15];
    reg [31:0] c0_data [0:15];

    // Core 1 Private L1 Cache (16 lines)
    reg [1:0]  c1_st   [0:15];
    reg [3:0]  c1_tag  [0:15];
    reg [31:0] c1_data [0:15];

    assign c0_state_dbg = c0_st[c0_addr[3:0]];
    assign c1_state_dbg = c1_st[c1_addr[3:0]];

    wire [3:0] c0_idx = c0_addr[3:0], c0_tg = c0_addr[7:4];
    wire [3:0] c1_idx = c1_addr[3:0], c1_tg = c1_addr[7:4];

    wire c0_hit_c0 = (c0_st[c0_idx] != ST_I) && (c0_tag[c0_idx] == c0_tg);
    wire c0_hit_c1 = (c1_st[c0_idx] != ST_I) && (c1_tag[c0_idx] == c0_tg);

    wire c1_hit_c1 = (c1_st[c1_idx] != ST_I) && (c1_tag[c1_idx] == c1_tg);
    wire c1_hit_c0 = (c0_st[c1_idx] != ST_I) && (c0_tag[c1_idx] == c1_tg);

    integer i;
    reg [31:0] bus_data;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            c0_ack <= 1'b0; c1_ack <= 1'b0;
            c0_rdata <= 32'd0; c1_rdata <= 32'd0;
            snoop_interventions <= 32'd0;
            snoop_invalidations <= 32'd0;
            for (i = 0; i < 16; i = i + 1) begin
                c0_st[i] <= ST_I; c0_tag[i] <= 4'd0; c0_data[i] <= 32'd0;
                c1_st[i] <= ST_I; c1_tag[i] <= 4'd0; c1_data[i] <= 32'd0;
            end
        end else begin
            c0_ack <= 1'b0;
            c1_ack <= 1'b0;

            // ---- Coherent Bus Arbiter: Core 0 Priority, then Core 1 ----
            if (c0_req) begin
                c0_ack <= 1'b1;
                if (!c0_we) begin
                    // Core 0 READ
                    if (c0_hit_c0) begin
                        c0_rdata <= c0_data[c0_idx];
                    end else begin
                        // Evict Core 0 dirty line if replacing another tag
                        if (c0_st[c0_idx] == ST_M)
                            dram[{c0_tag[c0_idx], c0_idx}] <= c0_data[c0_idx];

                        // Emit BusRd(c0_addr) -> Snoop Core 1!
                        if (c0_hit_c1) begin
                            if (c1_st[c0_idx] == ST_M) begin
                                // Cache-to-cache intervention! Core 1 flushes M -> S + DRAM
                                bus_data = c1_data[c0_idx];
                                dram[c0_addr] <= bus_data;
                                snoop_interventions <= snoop_interventions + 32'd1;
                            end else begin
                                bus_data = c1_data[c0_idx];
                            end
                            c1_st[c0_idx]   <= ST_S;
                            c0_st[c0_idx]   <= ST_S;
                            c0_tag[c0_idx]  <= c0_tg;
                            c0_data[c0_idx] <= bus_data;
                            c0_rdata        <= bus_data;
                        end else begin
                            // Not in peer -> load Exclusive (E)!
                            c0_st[c0_idx]   <= ST_E;
                            c0_tag[c0_idx]  <= c0_tg;
                            c0_data[c0_idx] <= dram[c0_addr];
                            c0_rdata        <= dram[c0_addr];
                        end
                    end
                end else begin
                    // Core 0 WRITE
                    if (c0_hit_c0 && (c0_st[c0_idx] == ST_E || c0_st[c0_idx] == ST_M)) begin
                        // Silent upgrade E -> M (or M -> M), zero bus traffic!
                        c0_st[c0_idx]   <= ST_M;
                        c0_data[c0_idx] <= c0_wdata;
                    end else begin
                        if (!c0_hit_c0 && c0_st[c0_idx] == ST_M)
                            dram[{c0_tag[c0_idx], c0_idx}] <= c0_data[c0_idx];

                        // Emit BusRdX(c0_addr) -> Invalidate Core 1!
                        if (c0_hit_c1) begin
                            if (c1_st[c0_idx] == ST_M)
                                snoop_interventions <= snoop_interventions + 32'd1;
                            c1_st[c0_idx] <= ST_I;
                            snoop_invalidations <= snoop_invalidations + 32'd1;
                        end
                        c0_st[c0_idx]   <= ST_M;
                        c0_tag[c0_idx]  <= c0_tg;
                        c0_data[c0_idx] <= c0_wdata;
                    end
                end
            end else if (c1_req) begin
                c1_ack <= 1'b1;
                if (!c1_we) begin
                    // Core 1 READ
                    if (c1_hit_c1) begin
                        c1_rdata <= c1_data[c1_idx];
                    end else begin
                        if (c1_st[c1_idx] == ST_M)
                            dram[{c1_tag[c1_idx], c1_idx}] <= c1_data[c1_idx];

                        // Emit BusRd(c1_addr) -> Snoop Core 0!
                        if (c1_hit_c0) begin
                            if (c0_st[c1_idx] == ST_M) begin
                                bus_data = c0_data[c1_idx];
                                dram[c1_addr] <= bus_data;
                                snoop_interventions <= snoop_interventions + 32'd1;
                            end else begin
                                bus_data = c0_data[c1_idx];
                            end
                            c0_st[c1_idx]   <= ST_S;
                            c1_st[c1_idx]   <= ST_S;
                            c1_tag[c1_idx]  <= c1_tg;
                            c1_data[c1_idx] <= bus_data;
                            c1_rdata        <= bus_data;
                        end else begin
                            c1_st[c1_idx]   <= ST_E;
                            c1_tag[c1_idx]  <= c1_tg;
                            c1_data[c1_idx] <= dram[c1_addr];
                            c1_rdata        <= dram[c1_addr];
                        end
                    end
                end else begin
                    // Core 1 WRITE
                    if (c1_hit_c1 && (c1_st[c1_idx] == ST_E || c1_st[c1_idx] == ST_M)) begin
                        c1_st[c1_idx]   <= ST_M;
                        c1_data[c1_idx] <= c1_wdata;
                    end else begin
                        if (!c1_hit_c1 && c1_st[c1_idx] == ST_M)
                            dram[{c1_tag[c1_idx], c1_idx}] <= c1_data[c1_idx];

                        // Emit BusRdX(c1_addr) -> Invalidate Core 0!
                        if (c1_hit_c0) begin
                            if (c0_st[c1_idx] == ST_M)
                                snoop_interventions <= snoop_interventions + 32'd1;
                            c0_st[c1_idx] <= ST_I;
                            snoop_invalidations <= snoop_invalidations + 32'd1;
                        end
                        c1_st[c1_idx]   <= ST_M;
                        c1_tag[c1_idx]  <= c1_tg;
                        c1_data[c1_idx] <= c1_wdata;
                    end
                end
            end
        end
    end
endmodule

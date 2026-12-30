// =============================================================================
// ra_spi_cfg.v - Single-clock-domain 24-bit SPI Mode-0 config & LUT bank
//
// SPI frame (24 bits, MSB-first, CPOL=0, CPHA=0):
//   Bit  23    : RW (1 = Write, 0 = Read)
//   Bits 22:16 : ADDR[6:0]
//   Bits 15:0  : WDATA[15:0] (for write) / RDATA[15:0] shifted out on MISO (read)
//
// All SPI pins are 2-FF synchronized into the single core `clk` domain so
// Cadence Genus/Innovus only needs ONE clock tree (requires f_sck <= f_clk/8).
// Also houses the chip's shared 256x8 programmable LUT bank.
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_spi_cfg (
    input  wire               clk,
    input  wire               rst_n,

    // SPI pins (mode 0, sampled in clk domain)
    input  wire               spi_sck,
    input  wire               spi_cs_n,
    input  wire               spi_mosi,
    output reg                spi_miso,

    // Status & telemetry inputs from datapath
    input  wire               stat_busy,
    input  wire               stat_irq,
    input  wire               stat_in_ready,
    input  wire               stat_out_valid,
    input  wire [31:0]        stat_cycles,
    input  wire [31:0]        stat_act_cnt,
    input  wire [31:0]        stat_skip_cnt,
    input  wire [31:0]        stat_out_bytes,

    // Control & configuration outputs
    output reg  [2:0]         cfg_mode,
    output reg                cfg_en,
    output reg                cfg_soft_rst,     // 1-cycle pulse
    output reg                cfg_clr_stats,    // 1-cycle pulse
    output reg                cfg_w_stream,
    output reg                cfg_elastic_en,
    output reg                cfg_relu,
    output reg                cfg_reset_row,    // 1-cycle pulse

    output reg  [11:0]        cfg_k,
    output reg  [3:0]         cfg_shr,
    output reg  [2:0]         cfg_pe_active,

    output reg  [2:0]         cfg_add_sa,
    output reg  [2:0]         cfg_add_sb,
    output reg  [2:0]         cfg_add_shr,
    output reg  [2:0]         cfg_add_shl,
    output reg                cfg_add_relu,

    output reg  signed [7:0]  cfg_tau,
    output reg  [6:0]         cfg_c_gate,
    output reg  [9:0]         cfg_row_w,
    output reg  [9:0]         cfg_quota,
    output reg  [6:0]         cfg_c_warp,

    output reg  signed [31:0] cfg_bias0,
    output reg  signed [31:0] cfg_bias1,
    output reg  signed [31:0] cfg_bias2,
    output reg  signed [31:0] cfg_bias3,

    output reg  [143:0]       cfg_csc_coef,
    output reg  [47:0]        cfg_csc_pre,
    output reg  [47:0]        cfg_csc_post,

    // Weight bank SPI write port
    output reg                spi_w_we,
    output reg  [7:0]         spi_w_addr,
    output reg  [15:0]        spi_w_data,
    output reg                spi_w_ptr_set,

    // Shared 256x8 LUT combinational read port (used by OP_LUT & OP_DECIDE)
    input  wire [7:0]         lut_raddr,
    output wire [7:0]         lut_rdata
);
    // -------------------------------------------------------------------------
    // 2-FF synchronizers + edge detect for SPI pins
    // -------------------------------------------------------------------------
    reg [2:0] sck_sync;
    reg [1:0] cs_sync;
    reg [1:0] mosi_sync;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sck_sync  <= 3'b000;
            cs_sync   <= 2'b11;
            mosi_sync <= 2'b00;
        end else begin
            sck_sync  <= {sck_sync[1:0],  spi_sck};
            cs_sync   <= {cs_sync[0],     spi_cs_n};
            mosi_sync <= {mosi_sync[0],   spi_mosi};
        end
    end

    wire cs_active = !cs_sync[1];
    wire sck_rise  = (sck_sync[2:1] == 2'b01);
    wire sck_fall  = (sck_sync[2:1] == 2'b10);
    wire mosi_s    = mosi_sync[1];

    // -------------------------------------------------------------------------
    // Shared 256x8 programmable LUT bank
    // -------------------------------------------------------------------------
    reg [7:0] lut_mem [0:255];
    reg [7:0] lut_ptr;
    reg [7:0] w_ptr_reg;
    assign lut_rdata = lut_mem[lut_raddr];

    // -------------------------------------------------------------------------
    // SPI shift registers (24-bit frame)
    // -------------------------------------------------------------------------
    reg [4:0]  bit_cnt;
    reg [23:0] rx_shift;
    reg [15:0] tx_shift;
    reg        hdr_rw;
    reg [6:0]  hdr_addr;

    // Combinational readback mux (evaluated when bit 7 is sampled)
    wire [6:0] rd_addr_now = {rx_shift[5:0], mosi_s};
    reg [15:0] rd_mux;

    always @(*) begin
        case (rd_addr_now)
            7'h00: rd_mux = 16'h0180; // CHIP_ID_LO: 180 nm rev
            7'h01: rd_mux = 16'h5241; // CHIP_ID_HI: "RA" (Restoration Accelerator)
            7'h02: rd_mux = {6'd0, 1'b0, cfg_relu, cfg_elastic_en, cfg_w_stream,
                             1'b0, 1'b0, cfg_en, cfg_mode};
            7'h03: rd_mux = {8'd0, 1'b0, cfg_mode, stat_out_valid, stat_in_ready, stat_irq, stat_busy};
            7'h04: rd_mux = {cfg_shr, cfg_k};
            7'h05: rd_mux = {13'd0, cfg_pe_active};
            7'h06: rd_mux = {3'd0, cfg_add_relu, cfg_add_shl, cfg_add_shr, cfg_add_sb, cfg_add_sa};
            7'h07: rd_mux = {1'b0, cfg_c_gate, cfg_tau};
            7'h08: rd_mux = {6'd0, cfg_row_w};
            7'h09: rd_mux = {6'd0, cfg_quota};
            7'h0A: rd_mux = {9'd0, cfg_c_warp};
            7'h10: rd_mux = cfg_bias0[15:0];
            7'h11: rd_mux = cfg_bias0[31:16];
            7'h12: rd_mux = cfg_bias1[15:0];
            7'h13: rd_mux = cfg_bias1[31:16];
            7'h14: rd_mux = cfg_bias2[15:0];
            7'h15: rd_mux = cfg_bias2[31:16];
            7'h16: rd_mux = cfg_bias3[15:0];
            7'h17: rd_mux = cfg_bias3[31:16];
            7'h18: rd_mux = {8'd0, lut_ptr};
            7'h19: rd_mux = {lut_mem[lut_ptr + 8'd1], lut_mem[lut_ptr]};
            7'h1A: rd_mux = {8'd0, w_ptr_reg};
            7'h20: rd_mux = cfg_csc_coef[15:0];
            7'h21: rd_mux = cfg_csc_coef[31:16];
            7'h22: rd_mux = cfg_csc_coef[47:32];
            7'h23: rd_mux = cfg_csc_coef[63:48];
            7'h24: rd_mux = cfg_csc_coef[79:64];
            7'h25: rd_mux = cfg_csc_coef[95:80];
            7'h26: rd_mux = cfg_csc_coef[111:96];
            7'h27: rd_mux = cfg_csc_coef[127:112];
            7'h28: rd_mux = cfg_csc_coef[143:128];
            7'h29: rd_mux = cfg_csc_pre[15:0];
            7'h2A: rd_mux = cfg_csc_pre[31:16];
            7'h2B: rd_mux = cfg_csc_pre[47:32];
            7'h2C: rd_mux = cfg_csc_post[15:0];
            7'h2D: rd_mux = cfg_csc_post[31:16];
            7'h2E: rd_mux = cfg_csc_post[47:32];
            7'h30: rd_mux = stat_cycles[15:0];
            7'h31: rd_mux = stat_cycles[31:16];
            7'h32: rd_mux = stat_act_cnt[15:0];
            7'h33: rd_mux = stat_act_cnt[31:16];
            7'h34: rd_mux = stat_skip_cnt[15:0];
            7'h35: rd_mux = stat_skip_cnt[31:16];
            7'h36: rd_mux = stat_out_bytes[15:0];
            7'h37: rd_mux = stat_out_bytes[31:16];
            default: rd_mux = 16'h0000;
        endcase
    end

    wire [15:0] wr_data_now = {rx_shift[14:0], mosi_s};

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bit_cnt        <= 5'd0;
            rx_shift       <= 24'd0;
            tx_shift       <= 16'd0;
            hdr_rw         <= 1'b0;
            hdr_addr       <= 7'd0;
            spi_miso       <= 1'b0;

            cfg_mode       <= 3'd0;
            cfg_en         <= 1'b0;
            cfg_soft_rst   <= 1'b0;
            cfg_clr_stats  <= 1'b0;
            cfg_w_stream   <= 1'b0;
            cfg_elastic_en <= 1'b0;
            cfg_relu       <= 1'b0;
            cfg_reset_row  <= 1'b0;

            cfg_k          <= 12'd1;
            cfg_shr        <= 4'd0;
            cfg_pe_active  <= 3'd4;

            cfg_add_sa     <= 3'd0;
            cfg_add_sb     <= 3'd0;
            cfg_add_shr    <= 3'd0;
            cfg_add_shl    <= 3'd0;
            cfg_add_relu   <= 1'b0;

            cfg_tau        <= 8'sd0;
            cfg_c_gate     <= 7'd16;
            cfg_row_w      <= 10'd176;
            cfg_quota      <= 10'd176;
            cfg_c_warp     <= 7'd16;

            cfg_bias0      <= 32'sd0;
            cfg_bias1      <= 32'sd0;
            cfg_bias2      <= 32'sd0;
            cfg_bias3      <= 32'sd0;

            // Default Q12 identity CSC matrix (4096 = 16'h1000 on diagonal)
            cfg_csc_coef   <= {16'h1000, 16'h0000, 16'h0000,
                               16'h0000, 16'h1000, 16'h0000,
                               16'h0000, 16'h0000, 16'h1000};
            cfg_csc_pre    <= 48'd0;
            cfg_csc_post   <= 48'd0;

            lut_ptr        <= 8'd0;
            w_ptr_reg      <= 8'd0;
            for (i = 0; i < 256; i = i + 1)
                lut_mem[i] <= 8'd0;

            spi_w_we       <= 1'b0;
            spi_w_addr     <= 8'd0;
            spi_w_data     <= 16'd0;
            spi_w_ptr_set  <= 1'b0;
        end else begin
            // Self-clearing 1-cycle pulses
            cfg_soft_rst  <= 1'b0;
            cfg_clr_stats <= 1'b0;
            cfg_reset_row <= 1'b0;
            spi_w_we      <= 1'b0;
            spi_w_ptr_set <= 1'b0;

            if (!cs_active) begin
                bit_cnt  <= 5'd0;
                spi_miso <= 1'b0;
            end else begin
                if (sck_rise) begin
                    rx_shift <= {rx_shift[22:0], mosi_s};
                    if (bit_cnt == 5'd7) begin
                        hdr_rw   <= rx_shift[6];
                        hdr_addr <= rd_addr_now;
                        tx_shift <= rd_mux;
                    end
                    if (bit_cnt == 5'd23) begin
                        // Complete 24-bit frame
                        if (hdr_rw) begin
                            case (hdr_addr)
                                7'h02: begin
                                    cfg_mode       <= wr_data_now[2:0];
                                    cfg_en         <= wr_data_now[3];
                                    cfg_soft_rst   <= wr_data_now[4];
                                    cfg_clr_stats  <= wr_data_now[5];
                                    cfg_w_stream   <= wr_data_now[6];
                                    cfg_elastic_en <= wr_data_now[7];
                                    cfg_relu       <= wr_data_now[8];
                                    cfg_reset_row  <= wr_data_now[10];
                                end
                                7'h04: begin
                                    cfg_k   <= wr_data_now[11:0];
                                    cfg_shr <= wr_data_now[15:12];
                                end
                                7'h05: cfg_pe_active <= wr_data_now[2:0];
                                7'h06: begin
                                    cfg_add_sa   <= wr_data_now[2:0];
                                    cfg_add_sb   <= wr_data_now[5:3];
                                    cfg_add_shr  <= wr_data_now[8:6];
                                    cfg_add_shl  <= wr_data_now[11:9];
                                    cfg_add_relu <= wr_data_now[12];
                                end
                                7'h07: begin
                                    cfg_tau    <= wr_data_now[7:0];
                                    cfg_c_gate <= wr_data_now[14:8];
                                end
                                7'h08: cfg_row_w  <= wr_data_now[9:0];
                                7'h09: cfg_quota  <= wr_data_now[9:0];
                                7'h0A: cfg_c_warp <= wr_data_now[6:0];
                                7'h10: cfg_bias0[15:0]  <= wr_data_now;
                                7'h11: cfg_bias0[31:16] <= wr_data_now;
                                7'h12: cfg_bias1[15:0]  <= wr_data_now;
                                7'h13: cfg_bias1[31:16] <= wr_data_now;
                                7'h14: cfg_bias2[15:0]  <= wr_data_now;
                                7'h15: cfg_bias2[31:16] <= wr_data_now;
                                7'h16: cfg_bias3[15:0]  <= wr_data_now;
                                7'h17: cfg_bias3[31:16] <= wr_data_now;
                                7'h18: lut_ptr          <= wr_data_now[7:0];
                                7'h19: begin
                                    lut_mem[lut_ptr]        <= wr_data_now[7:0];
                                    lut_mem[lut_ptr + 8'd1] <= wr_data_now[15:8];
                                    lut_ptr                 <= lut_ptr + 8'd2;
                                end
                                7'h1A: begin
                                    w_ptr_reg     <= wr_data_now[7:0];
                                    spi_w_addr    <= wr_data_now[7:0];
                                    spi_w_ptr_set <= 1'b1;
                                end
                                7'h1B: begin
                                    spi_w_we   <= 1'b1;
                                    spi_w_addr <= w_ptr_reg;
                                    spi_w_data <= wr_data_now;
                                    w_ptr_reg  <= w_ptr_reg + 8'd2;
                                end
                                7'h20: cfg_csc_coef[15:0]    <= wr_data_now;
                                7'h21: cfg_csc_coef[31:16]   <= wr_data_now;
                                7'h22: cfg_csc_coef[47:32]   <= wr_data_now;
                                7'h23: cfg_csc_coef[63:48]   <= wr_data_now;
                                7'h24: cfg_csc_coef[79:64]   <= wr_data_now;
                                7'h25: cfg_csc_coef[95:80]   <= wr_data_now;
                                7'h26: cfg_csc_coef[111:96]  <= wr_data_now;
                                7'h27: cfg_csc_coef[127:112] <= wr_data_now;
                                7'h28: cfg_csc_coef[143:128] <= wr_data_now;
                                7'h29: cfg_csc_pre[15:0]     <= wr_data_now;
                                7'h2A: cfg_csc_pre[31:16]    <= wr_data_now;
                                7'h2B: cfg_csc_pre[47:32]    <= wr_data_now;
                                7'h2C: cfg_csc_post[15:0]    <= wr_data_now;
                                7'h2D: cfg_csc_post[31:16]   <= wr_data_now;
                                7'h2E: cfg_csc_post[47:32]   <= wr_data_now;
                                default: ;
                            endcase
                        end else if (hdr_addr == 7'h19) begin
                            lut_ptr <= lut_ptr + 8'd2;
                        end
                        bit_cnt <= 5'd0;
                    end else begin
                        bit_cnt <= bit_cnt + 5'd1;
                    end
                end

                // Drive MISO on falling SCK edge for bits 8..23
                if (sck_fall) begin
                    if (bit_cnt >= 5'd8 && !hdr_rw) begin
                        spi_miso <= tx_shift[15];
                        tx_shift <= {tx_shift[14:0], 1'b0};
                    end else begin
                        spi_miso <= 1'b0;
                    end
                end
            end
        end
    end
endmodule

`default_nettype wire

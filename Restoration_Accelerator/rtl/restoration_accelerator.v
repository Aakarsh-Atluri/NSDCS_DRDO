// =============================================================================
// restoration_accelerator.v - Restoration Accelerator Top-Level (SCL Mohali 180 nm CMOS MPW)
//
// Target Die : 2 mm x 2 mm, pure standard-cell synthesis (0 SRAM macros)
// Pin Count  : 26 signal pins (fits 40 / 48 / 64-pin CQFP or CPGA with ample
//              VDD/VSS core & I/O power pads)
// Clocking   : Single clock domain (`clk`, target 50 MHz)
//
// Executes EVERY operation of Restoration Network (trained INT8 model) bit-exact to
// reference integer model plus Q12 3x3 programmable CSC (bit-exact to Q12 CSC spec):
//   Mode 0: OP_CONV_MAC (4-lane INT8 Conv/ConvT, weight-stationary & stream-K,
//                        elastic MAC skip, bias, round-half-up shift, ReLU)
//   Mode 1: OP_WARP     (bounded R=2 1/16-px bilinear gather/warp)
//   Mode 2: OP_DECIDE   (elastic row-quota gate + shared 256x8 sigmoid LUT)
//   Mode 3: OP_BLEND    (convex recurrent state updater)
//   Mode 4: OP_ADD      (scaled residual / skip adder)
//   Mode 5: OP_LUT      (256x8 LUT: lut_x / lut_offlut / lut_out)
//   Mode 6: OP_CSC      (3x3 Q12 color-space converter)
//   Mode 7: OP_LOOP / OP_LOAD_W (hardware pad loopback or fast weight load)
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module restoration_accelerator (
    input  wire       clk,
    input  wire       rst_n,

    // Single-domain SPI configuration & telemetry interface (4 pins)
    input  wire       spi_sck,
    input  wire       spi_cs_n,
    input  wire       spi_mosi,
    output wire       spi_miso,

    // 8-bit input stream (10 pins)
    input  wire [7:0] in_data,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire       in_last,

    // 8-bit output stream (10 pins)
    output wire [7:0] out_data,
    output wire       out_valid,
    input  wire       out_ready,
    output wire       out_last,

    // Status & interrupt (2 pins)
    output wire       busy,
    output wire       irq
);
    // -------------------------------------------------------------------------
    // Reset synchronizer (async assert, synchronous deassert)
    // -------------------------------------------------------------------------
    reg rst_s1, rst_s2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rst_s1 <= 1'b0;
            rst_s2 <= 1'b0;
        end else begin
            rst_s1 <= 1'b1;
            rst_s2 <= rst_s1;
        end
    end
    wire rst_sync_n = rst_s2;

    // -------------------------------------------------------------------------
    // Configuration registers & shared 256x8 LUT bank
    // -------------------------------------------------------------------------
    wire [2:0]         cfg_mode;
    wire               cfg_en;
    wire               cfg_soft_rst;
    wire               cfg_clr_stats;
    wire               cfg_w_stream;
    wire               cfg_elastic_en;
    wire               cfg_relu;
    wire               cfg_reset_row;
    wire [11:0]        cfg_k;
    wire [3:0]         cfg_shr;
    wire [2:0]         cfg_pe_active;
    wire [2:0]         cfg_add_sa, cfg_add_sb, cfg_add_shr, cfg_add_shl;
    wire               cfg_add_relu;
    wire signed [7:0]  cfg_tau;
    wire [6:0]         cfg_c_gate;
    wire [9:0]         cfg_row_w;
    wire [9:0]         cfg_quota;
    wire [6:0]         cfg_c_warp;
    wire signed [31:0] cfg_bias0, cfg_bias1, cfg_bias2, cfg_bias3;
    wire [143:0]       cfg_csc_coef;
    wire [47:0]        cfg_csc_pre, cfg_csc_post;
    wire               spi_w_we;
    wire [7:0]         spi_w_addr;
    wire [15:0]        spi_w_data;
    wire               spi_w_ptr_set;

    wire [7:0]         dec_lut_addr;
    wire [7:0]         lut_raddr = (cfg_mode == 3'd2) ? dec_lut_addr : in_data;
    wire [7:0]         lut_rdata;

    // Telemetry counters
    reg [31:0]         stat_cycles;
    reg [31:0]         stat_act_cnt;
    reg [31:0]         stat_skip_cnt;
    reg [31:0]         stat_out_bytes;
    reg                irq_reg;

    assign irq = irq_reg;

    ra_spi_cfg u_cfg (
        .clk            (clk),
        .rst_n          (rst_sync_n),
        .spi_sck        (spi_sck),
        .spi_cs_n       (spi_cs_n),
        .spi_mosi       (spi_mosi),
        .spi_miso       (spi_miso),
        .stat_busy      (busy),
        .stat_irq       (irq_reg),
        .stat_in_ready  (in_ready),
        .stat_out_valid (out_valid),
        .stat_cycles    (stat_cycles),
        .stat_act_cnt   (stat_act_cnt),
        .stat_skip_cnt  (stat_skip_cnt),
        .stat_out_bytes (stat_out_bytes),
        .cfg_mode       (cfg_mode),
        .cfg_en         (cfg_en),
        .cfg_soft_rst   (cfg_soft_rst),
        .cfg_clr_stats  (cfg_clr_stats),
        .cfg_w_stream   (cfg_w_stream),
        .cfg_elastic_en (cfg_elastic_en),
        .cfg_relu       (cfg_relu),
        .cfg_reset_row  (cfg_reset_row),
        .cfg_k          (cfg_k),
        .cfg_shr        (cfg_shr),
        .cfg_pe_active  (cfg_pe_active),
        .cfg_add_sa     (cfg_add_sa),
        .cfg_add_sb     (cfg_add_sb),
        .cfg_add_shr    (cfg_add_shr),
        .cfg_add_shl    (cfg_add_shl),
        .cfg_add_relu   (cfg_add_relu),
        .cfg_tau        (cfg_tau),
        .cfg_c_gate     (cfg_c_gate),
        .cfg_row_w      (cfg_row_w),
        .cfg_quota      (cfg_quota),
        .cfg_c_warp     (cfg_c_warp),
        .cfg_bias0      (cfg_bias0),
        .cfg_bias1      (cfg_bias1),
        .cfg_bias2      (cfg_bias2),
        .cfg_bias3      (cfg_bias3),
        .cfg_csc_coef   (cfg_csc_coef),
        .cfg_csc_pre    (cfg_csc_pre),
        .cfg_csc_post   (cfg_csc_post),
        .spi_w_we       (spi_w_we),
        .spi_w_addr     (spi_w_addr),
        .spi_w_data     (spi_w_data),
        .spi_w_ptr_set  (spi_w_ptr_set),
        .lut_raddr      (lut_raddr),
        .lut_rdata      (lut_rdata)
    );

    // -------------------------------------------------------------------------
    // Mode enables
    // -------------------------------------------------------------------------
    wire en_mac    = cfg_en && (cfg_mode == 3'd0);
    wire en_warp   = cfg_en && (cfg_mode == 3'd1);
    wire en_decide = cfg_en && (cfg_mode == 3'd2);
    wire en_blend  = cfg_en && (cfg_mode == 3'd3);
    wire en_add    = cfg_en && (cfg_mode == 3'd4);
    wire en_lut    = cfg_en && (cfg_mode == 3'd5);
    wire en_csc    = cfg_en && (cfg_mode == 3'd6);
    wire en_loop   = cfg_en && (cfg_mode == 3'd7) && !cfg_w_stream;
    wire en_loadw  = cfg_en && (cfg_mode == 3'd7) &&  cfg_w_stream;

    // Downstream output skid slice (breaks combinational out_ready -> in_ready)
    reg  [7:0] mux_out_data;
    reg        mux_out_last;
    reg        mux_out_valid;
    wire       skid_in_ready;
    wire [8:0] skid_out_bus;

    ra_skid #(.W(9)) u_out_skid (
        .clk     (clk),
        .rst_n   (rst_sync_n),
        .s_data  ({mux_out_last, mux_out_data}),
        .s_valid (mux_out_valid && !cfg_soft_rst),
        .s_ready (skid_in_ready),
        .m_data  (skid_out_bus),
        .m_valid (out_valid),
        .m_ready (out_ready)
    );
    assign out_data = skid_out_bus[7:0];
    assign out_last = skid_out_bus[8];

    // -------------------------------------------------------------------------
    // Processing Engines
    // -------------------------------------------------------------------------
    wire [7:0] mac_d, warp_d, dec_d, bld_d, add_d, csc_d;
    wire       mac_l, warp_l, dec_l, bld_l, add_l, csc_l;
    wire       mac_v, warp_v, dec_v, bld_v, add_v, csc_v;
    wire       mac_r, warp_r, dec_r, bld_r, add_r, csc_r;
    wire       mac_busy, warp_busy, dec_busy, bld_busy, add_busy, csc_busy;
    wire       mac_act_p, mac_skip_p, dec_act_p, dec_skip_p;

    ra_mac_engine u_mac (
        .clk            (clk),
        .rst_n          (rst_sync_n),
        .en             (en_mac),
        .load_w_en      (en_loadw),
        .flush          (cfg_soft_rst),
        .cfg_w_stream   (cfg_w_stream),
        .cfg_elastic_en (cfg_elastic_en),
        .cfg_relu       (cfg_relu),
        .cfg_k          (cfg_k),
        .cfg_shr        (cfg_shr),
        .cfg_pe_active  (cfg_pe_active),
        .cfg_bias0      (cfg_bias0),
        .cfg_bias1      (cfg_bias1),
        .cfg_bias2      (cfg_bias2),
        .cfg_bias3      (cfg_bias3),
        .spi_w_we       (spi_w_we),
        .spi_w_addr     (spi_w_addr),
        .spi_w_data     (spi_w_data),
        .spi_w_ptr_set  (spi_w_ptr_set),
        .s_data         (in_data),
        .s_last         (in_last),
        .s_valid        (in_valid && (en_mac || en_loadw)),
        .s_ready        (mac_r),
        .m_data         (mac_d),
        .m_last         (mac_l),
        .m_valid        (mac_v),
        .m_ready        (skid_in_ready && (cfg_mode == 3'd0)),
        .stat_act_pulse (mac_act_p),
        .stat_skip_pulse(mac_skip_p),
        .busy           (mac_busy)
    );

    ra_warp_unit u_warp (
        .clk        (clk),
        .rst_n      (rst_sync_n),
        .en         (en_warp),
        .flush      (cfg_soft_rst),
        .cfg_c_warp (cfg_c_warp),
        .s_data     (in_data),
        .s_last     (in_last),
        .s_valid    (in_valid && en_warp),
        .s_ready    (warp_r),
        .m_data     (warp_d),
        .m_last     (warp_l),
        .m_valid    (warp_v),
        .m_ready    (skid_in_ready && (cfg_mode == 3'd1)),
        .busy       (warp_busy)
    );

    ra_decide_unit u_decide (
        .clk            (clk),
        .rst_n          (rst_sync_n),
        .en             (en_decide),
        .flush          (cfg_soft_rst),
        .reset_row      (cfg_reset_row),
        .cfg_tau        (cfg_tau),
        .cfg_c_gate     (cfg_c_gate),
        .cfg_row_w      (cfg_row_w),
        .cfg_quota      (cfg_quota),
        .lut_addr       (dec_lut_addr),
        .lut_rdata      (lut_rdata),
        .s_data         (in_data),
        .s_last         (in_last),
        .s_valid        (in_valid && en_decide),
        .s_ready        (dec_r),
        .m_data         (dec_d),
        .m_last         (dec_l),
        .m_valid        (dec_v),
        .m_ready        (skid_in_ready && (cfg_mode == 3'd2)),
        .stat_act_pulse (dec_act_p),
        .stat_skip_pulse(dec_skip_p),
        .busy           (dec_busy)
    );

    ra_blend_unit u_blend (
        .clk     (clk),
        .rst_n   (rst_sync_n),
        .en      (en_blend),
        .flush   (cfg_soft_rst),
        .s_data  (in_data),
        .s_last  (in_last),
        .s_valid (in_valid && en_blend),
        .s_ready (bld_r),
        .m_data  (bld_d),
        .m_last  (bld_l),
        .m_valid (bld_v),
        .m_ready (skid_in_ready && (cfg_mode == 3'd3)),
        .busy    (bld_busy)
    );

    ra_add_unit u_add (
        .clk      (clk),
        .rst_n    (rst_sync_n),
        .en       (en_add),
        .flush    (cfg_soft_rst),
        .cfg_sa   (cfg_add_sa),
        .cfg_sb   (cfg_add_sb),
        .cfg_shr  (cfg_add_shr),
        .cfg_shl  (cfg_add_shl),
        .cfg_relu (cfg_add_relu),
        .s_data   (in_data),
        .s_last   (in_last),
        .s_valid  (in_valid && en_add),
        .s_ready  (add_r),
        .m_data   (add_d),
        .m_last   (add_l),
        .m_valid  (add_v),
        .m_ready  (skid_in_ready && (cfg_mode == 3'd4)),
        .busy     (add_busy)
    );

    ra_csc_unit u_csc (
        .clk      (clk),
        .rst_n    (rst_sync_n),
        .en       (en_csc),
        .flush    (cfg_soft_rst),
        .cfg_coef (cfg_csc_coef),
        .cfg_pre  (cfg_csc_pre),
        .cfg_post (cfg_csc_post),
        .s_data   (in_data),
        .s_last   (in_last),
        .s_valid  (in_valid && en_csc),
        .s_ready  (csc_r),
        .m_data   (csc_d),
        .m_last   (csc_l),
        .m_valid  (csc_v),
        .m_ready  (skid_in_ready && (cfg_mode == 3'd6)),
        .busy     (csc_busy)
    );

    // -------------------------------------------------------------------------
    // Mode 5 (OP_LUT) & Mode 7 (OP_LOOP) registered 1-cycle stage
    // -------------------------------------------------------------------------
    reg [7:0] direct_d;
    reg       direct_l;
    reg       direct_v;
    wire      direct_r = (en_lut || en_loop) && (!direct_v || skid_in_ready);
    wire      direct_fire = in_valid && direct_r;

    always @(posedge clk or negedge rst_sync_n) begin
        if (!rst_sync_n) begin
            direct_d <= 8'd0;
            direct_l <= 1'b0;
            direct_v <= 1'b0;
        end else if (cfg_soft_rst) begin
            direct_v <= 1'b0;
            direct_l <= 1'b0;
        end else begin
            if (direct_v && skid_in_ready && ((cfg_mode == 3'd5) || (cfg_mode == 3'd7))) begin
                direct_v <= 1'b0;
            end
            if (direct_fire) begin
                direct_d <= en_lut ? lut_rdata : in_data;
                direct_l <= in_last;
                direct_v <= 1'b1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Input ready & output stream mux
    // -------------------------------------------------------------------------
    reg in_r_mux;
    always @(*) begin
        case (cfg_mode)
            3'd0: in_r_mux = mac_r;
            3'd1: in_r_mux = warp_r;
            3'd2: in_r_mux = dec_r;
            3'd3: in_r_mux = bld_r;
            3'd4: in_r_mux = add_r;
            3'd5: in_r_mux = direct_r;
            3'd6: in_r_mux = csc_r;
            3'd7: in_r_mux = cfg_w_stream ? mac_r : direct_r;
            default: in_r_mux = 1'b0;
        endcase
    end
    assign in_ready = cfg_en && in_r_mux;

    always @(*) begin
        case (cfg_mode)
            3'd0: begin mux_out_data = mac_d;    mux_out_last = mac_l;    mux_out_valid = mac_v;    end
            3'd1: begin mux_out_data = warp_d;   mux_out_last = warp_l;   mux_out_valid = warp_v;   end
            3'd2: begin mux_out_data = dec_d;    mux_out_last = dec_l;    mux_out_valid = dec_v;    end
            3'd3: begin mux_out_data = bld_d;    mux_out_last = bld_l;    mux_out_valid = bld_v;    end
            3'd4: begin mux_out_data = add_d;    mux_out_last = add_l;    mux_out_valid = add_v;    end
            3'd5: begin mux_out_data = direct_d; mux_out_last = direct_l; mux_out_valid = direct_v; end
            3'd6: begin mux_out_data = csc_d;    mux_out_last = csc_l;    mux_out_valid = csc_v;    end
            3'd7: begin
                mux_out_data  = direct_d;
                mux_out_last  = direct_l;
                mux_out_valid = !cfg_w_stream && direct_v;
            end
            default: begin mux_out_data = 8'd0; mux_out_last = 1'b0; mux_out_valid = 1'b0; end
        endcase
    end

    assign busy = mac_busy || warp_busy || dec_busy || bld_busy || add_busy || csc_busy || direct_v || out_valid;

    // -------------------------------------------------------------------------
    // Telemetry counters & IRQ
    // -------------------------------------------------------------------------
    wire out_fire = out_valid && out_ready;

    always @(posedge clk or negedge rst_sync_n) begin
        if (!rst_sync_n) begin
            stat_cycles    <= 32'd0;
            stat_act_cnt   <= 32'd0;
            stat_skip_cnt  <= 32'd0;
            stat_out_bytes <= 32'd0;
            irq_reg        <= 1'b0;
        end else if (cfg_clr_stats || cfg_soft_rst) begin
            stat_cycles    <= 32'd0;
            stat_act_cnt   <= 32'd0;
            stat_skip_cnt  <= 32'd0;
            stat_out_bytes <= 32'd0;
            irq_reg        <= 1'b0;
        end else begin
            if (busy || (in_valid && in_ready))
                stat_cycles <= stat_cycles + 32'd1;
            if (mac_act_p || dec_act_p)
                stat_act_cnt <= stat_act_cnt + 32'd1;
            if (mac_skip_p || dec_skip_p)
                stat_skip_cnt <= stat_skip_cnt + 32'd1;
            if (out_fire) begin
                stat_out_bytes <= stat_out_bytes + 32'd1;
                if (out_last)
                    irq_reg <= 1'b1;
            end else if (en_loadw && in_valid && in_ready && in_last) begin
                irq_reg <= 1'b1;
            end
        end
    end
endmodule

`default_nettype wire

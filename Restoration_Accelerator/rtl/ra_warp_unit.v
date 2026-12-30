// =============================================================================
// ra_warp_unit.v - Bit-exact Restoration Accelerator bounded 1/16-px bilinear warp unit
// Matches reference integer model gather():
//   fy = dy[3:0], fx = dx[3:0] (exact two's-complement fractional parts 0..15)
//   w00 = (16-fy)*(16-fx), w01 = (16-fy)*fx, w10 = fy*(16-fx), w11 = fy*fx
//   hw  = sat8((w00*p00 + w01*p01 + w10*p10 + w11*p11 + 128) >>> 8)
//
// Stream protocol per pixel (cfg_c_warp channels, 1..64):
//   Byte 0: dy (signed INT8, 1/16 px)
//   Byte 1: dx (signed INT8, 1/16 px)
//   Then cfg_c_warp times:
//     4 signed INT8 bytes: p00, p01, p10, p11 -> emits 1 signed INT8 byte hw.
// Uses a single time-shared 9x8 signed multiplier to minimize 180 nm area!
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_warp_unit (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,
    input  wire       flush,

    input  wire [6:0] cfg_c_warp,    // channels per pixel (1..64)

    input  wire [7:0] s_data,
    input  wire       s_last,
    input  wire       s_valid,
    output wire       s_ready,

    output reg  [7:0] m_data,
    output reg        m_last,
    output reg        m_valid,
    input  wire       m_ready,
    output wire       busy
);
    localparam [1:0] ST_DY  = 2'd0;
    localparam [1:0] ST_DX  = 2'd1;
    localparam [1:0] ST_TAP = 2'd2;

    reg [1:0]         st;
    reg [3:0]         fy_reg;
    reg [8:0]         w00, w01, w10, w11;
    reg [1:0]         tap_cnt;       // 0..3 (p00, p01, p10, p11)
    reg [6:0]         ch_cnt;        // 0..cfg_c_warp-1
    reg signed [17:0] acc;

    wire [6:0] c_lim = (cfg_c_warp == 7'd0) ? 7'd1 : cfg_c_warp;

    wire out_can_take = !m_valid || m_ready;
    assign s_ready = en && ((st != ST_TAP) || (tap_cnt != 2'd3) || out_can_take);
    assign busy    = (st != ST_DY) || m_valid;

    wire in_fire = s_valid && s_ready;

    // Bilinear weight calculation when dx arrives
    wire [4:0] fy_c   = {1'b0, fy_reg};
    wire [4:0] fx_c   = {1'b0, s_data[3:0]};
    wire [4:0] inv_fy = 5'd16 - fy_c;
    wire [4:0] inv_fx = 5'd16 - fx_c;

    // Single time-shared 9x8 signed multiplier for tap accumulation
    reg [8:0] cur_w;
    always @(*) begin
        case (tap_cnt)
            2'd0:    cur_w = w00;
            2'd1:    cur_w = w01;
            2'd2:    cur_w = w10;
            default: cur_w = w11;
        endcase
    end

    wire signed [7:0]  cur_p    = s_data;
    wire signed [17:0] cur_prod = $signed({1'b0, cur_w}) * cur_p;
    wire signed [17:0] acc_base = (tap_cnt == 2'd0) ? 18'sd128 : acc;
    wire signed [17:0] acc_next = acc_base + cur_prod;
    wire signed [9:0]  res_sh   = acc_next[17:8];
    wire [7:0]         res_sat  = (res_sh > 10'sd127)  ? 8'd127 :
                                  (res_sh < -10'sd128) ? 8'h80  : res_sh[7:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st      <= ST_DY;
            fy_reg  <= 4'd0;
            w00     <= 9'd0;
            w01     <= 9'd0;
            w10     <= 9'd0;
            w11     <= 9'd0;
            tap_cnt <= 2'd0;
            ch_cnt  <= 7'd0;
            acc     <= 18'sd0;
            m_data  <= 8'd0;
            m_last  <= 1'b0;
            m_valid <= 1'b0;
        end else if (flush) begin
            st      <= ST_DY;
            tap_cnt <= 2'd0;
            ch_cnt  <= 7'd0;
            acc     <= 18'sd0;
            m_valid <= 1'b0;
            m_last  <= 1'b0;
        end else begin
            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end
            if (in_fire) begin
                case (st)
                    ST_DY: begin
                        fy_reg <= s_data[3:0];
                        st     <= ST_DX;
                    end
                    ST_DX: begin
                        w00     <= inv_fy * inv_fx;
                        w01     <= inv_fy * fx_c;
                        w10     <= fy_c   * inv_fx;
                        w11     <= fy_c   * fx_c;
                        tap_cnt <= 2'd0;
                        ch_cnt  <= 7'd0;
                        st      <= ST_TAP;
                    end
                    ST_TAP: begin
                        acc <= acc_next;
                        if (tap_cnt == 2'd3) begin
                            tap_cnt <= 2'd0;
                            m_data  <= res_sat;
                            m_last  <= s_last;
                            m_valid <= 1'b1;
                            if (ch_cnt == c_lim - 7'd1) begin
                                ch_cnt <= 7'd0;
                                st     <= ST_DY;
                            end else begin
                                ch_cnt <= ch_cnt + 7'd1;
                            end
                        end else begin
                            tap_cnt <= tap_cnt + 2'd1;
                        end
                    end
                    default: st <= ST_DY;
                endcase
            end
        end
    end
endmodule

`default_nettype wire

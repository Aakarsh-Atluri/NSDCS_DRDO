// =============================================================================
// ra_decide_unit.v - Bit-exact Restoration Accelerator elastic row-quota gate engine
// Matches reference integer model decide() and gate-decision spec:
//   act = (max_c g >= cfg_tau) && (row_act < cfg_quota)
//   en  = act (1 byte: 8'h01 or 8'h00)
//   z[c]= act ? lut_rdata(g[c]) : 8'h00
//
// Stream protocol per pixel (cfg_c_gate bytes in, 1 + cfg_c_gate bytes out):
//   In : g[0], g[1], ..., g[C-1] (signed INT8)
//   Out: en_byte, z[0], z[1], ..., z[C-1]
// Shares the chip's single 256x8 programmable LUT via (lut_addr -> lut_rdata).
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_decide_unit (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              en,
    input  wire              flush,
    input  wire              reset_row,

    input  wire signed [7:0] cfg_tau,
    input  wire [6:0]        cfg_c_gate,    // 1..64
    input  wire [9:0]        cfg_row_w,     // pixels per row (1..1023)
    input  wire [9:0]        cfg_quota,     // max active pixels per row (0..1023)

    // Shared 256x8 LUT combinational read port
    output wire [7:0]        lut_addr,
    input  wire [7:0]        lut_rdata,

    input  wire [7:0]        s_data,
    input  wire              s_last,
    input  wire              s_valid,
    output wire              s_ready,

    output reg  [7:0]        m_data,
    output reg               m_last,
    output reg               m_valid,
    input  wire              m_ready,

    output reg               stat_act_pulse,
    output reg               stat_skip_pulse,
    output wire              busy
);
    localparam [1:0] ST_COLLECT = 2'd0;
    localparam [1:0] ST_EMIT_EN = 2'd1;
    localparam [1:0] ST_EMIT_Z  = 2'd2;

    reg [1:0]        st;
    reg [7:0]        g_buf [0:63];
    reg [5:0]        ch_cnt;
    reg signed [7:0] g_max;
    reg              pix_act;
    reg              pix_last;
    reg [9:0]        col_cnt;
    reg [9:0]        row_act;

    wire [6:0] c_lim = (cfg_c_gate == 7'd0) ? 7'd1 :
                       (cfg_c_gate > 7'd64) ? 7'd64 : cfg_c_gate;
    wire [9:0] w_lim = (cfg_row_w  == 10'd0) ? 10'd1 : cfg_row_w;

    assign s_ready  = en && (st == ST_COLLECT);
    assign busy     = (st != ST_COLLECT) || (ch_cnt != 6'd0) || m_valid;
    assign lut_addr = g_buf[ch_cnt];

    wire in_fire      = s_valid && s_ready;
    wire out_can_take = !m_valid || m_ready;

    wire signed [7:0] in_s    = s_data;
    wire signed [7:0] max_nxt = (ch_cnt == 6'd0) ? in_s :
                                ((in_s > g_max)  ? in_s : g_max);
    wire act_dec = (max_nxt >= cfg_tau) && (row_act < cfg_quota);

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st              <= ST_COLLECT;
            ch_cnt          <= 6'd0;
            g_max           <= -8'sd128;
            pix_act         <= 1'b0;
            pix_last        <= 1'b0;
            col_cnt         <= 10'd0;
            row_act         <= 10'd0;
            m_data          <= 8'd0;
            m_last          <= 1'b0;
            m_valid         <= 1'b0;
            stat_act_pulse  <= 1'b0;
            stat_skip_pulse <= 1'b0;
            for (i = 0; i < 64; i = i + 1)
                g_buf[i] <= 8'd0;
        end else if (flush) begin
            st              <= ST_COLLECT;
            ch_cnt          <= 6'd0;
            g_max           <= -8'sd128;
            pix_act         <= 1'b0;
            pix_last        <= 1'b0;
            col_cnt         <= 10'd0;
            row_act         <= 10'd0;
            m_valid         <= 1'b0;
            m_last          <= 1'b0;
            stat_act_pulse  <= 1'b0;
            stat_skip_pulse <= 1'b0;
        end else begin
            stat_act_pulse  <= 1'b0;
            stat_skip_pulse <= 1'b0;

            if (reset_row) begin
                col_cnt <= 10'd0;
                row_act <= 10'd0;
            end

            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end

            case (st)
                ST_COLLECT: begin
                    if (in_fire) begin
                        g_buf[ch_cnt] <= s_data;
                        g_max         <= max_nxt;
                        if ({1'b0, ch_cnt} == (c_lim - 7'd1)) begin
                            ch_cnt   <= 6'd0;
                            pix_act  <= act_dec;
                            pix_last <= s_last;
                            if (act_dec) stat_act_pulse  <= 1'b1;
                            else         stat_skip_pulse <= 1'b1;

                            if (col_cnt == w_lim - 10'd1) begin
                                col_cnt <= 10'd0;
                                row_act <= 10'd0;
                            end else begin
                                col_cnt <= col_cnt + 10'd1;
                                row_act <= row_act + (act_dec ? 10'd1 : 10'd0);
                            end
                            st <= ST_EMIT_EN;
                        end else begin
                            ch_cnt <= ch_cnt + 6'd1;
                        end
                    end
                end

                ST_EMIT_EN: begin
                    if (out_can_take) begin
                        m_data  <= {7'd0, pix_act};
                        m_last  <= 1'b0;
                        m_valid <= 1'b1;
                        ch_cnt  <= 6'd0;
                        st      <= ST_EMIT_Z;
                    end
                end

                ST_EMIT_Z: begin
                    if (out_can_take) begin
                        m_data  <= pix_act ? lut_rdata : 8'd0;
                        m_valid <= 1'b1;
                        if ({1'b0, ch_cnt} == (c_lim - 7'd1)) begin
                            m_last <= pix_last;
                            ch_cnt <= 6'd0;
                            st     <= ST_COLLECT;
                        end else begin
                            m_last <= 1'b0;
                            ch_cnt <= ch_cnt + 6'd1;
                        end
                    end
                end

                default: st <= ST_COLLECT;
            endcase
        end
    end
endmodule

`default_nettype wire

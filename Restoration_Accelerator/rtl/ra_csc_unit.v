// =============================================================================
// ra_csc_unit.v - Bit-exact Q12 3x3 programmable color-space converter
// Matches Restoration Accelerator Q12 CSC spec bit-for-bit using a single time-shared
// 17x16 signed multiplier (area-optimized for 2mm x 2mm SCL 180 nm die):
//   for i in 0..2:
//     acc_i = sum_{j=0..2} coef[i][j] * (x_j + pre_j)
//     y_i   = clamp(((acc_i + 2048) >>> 12) + post_i, 0, 255)
//
// Stream protocol: 3 input bytes (x0, x1, x2) -> 3 output bytes (y0, y1, y2).
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_csc_unit (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         en,
    input  wire         flush,

    input  wire [143:0] cfg_coef,    // 9 x signed 16-bit Q12: coef[i][j] at 16*(3*i+j)
    input  wire [47:0]  cfg_pre,     // 3 x signed 16-bit
    input  wire [47:0]  cfg_post,    // 3 x signed 16-bit

    input  wire [7:0]   s_data,
    input  wire         s_last,
    input  wire         s_valid,
    output wire         s_ready,

    output reg  [7:0]   m_data,
    output reg          m_last,
    output reg          m_valid,
    input  wire         m_ready,
    output wire         busy
);
    localparam [1:0] ST_IN   = 2'd0;
    localparam [1:0] ST_CALC = 2'd1;
    localparam [1:0] ST_OUT  = 2'd2;

    reg [1:0]         st;
    reg [1:0]         in_cnt;
    reg [1:0]         out_i;
    reg [1:0]         in_j;
    reg               pix_last;

    reg [7:0]         x0, x1, x2;
    reg signed [34:0] acc;
    reg [7:0]         y0, y1, y2;

    assign s_ready = en && (st == ST_IN);
    assign busy    = (st != ST_IN) || (in_cnt != 2'd0) || m_valid;

    wire in_fire      = s_valid && s_ready;
    wire out_can_take = !m_valid || m_ready;

    // Select x[in_j], pre[in_j], coef[out_i][in_j], post[out_i]
    reg [7:0]         cur_x;
    reg signed [15:0] cur_pre;
    reg signed [15:0] cur_post;
    reg signed [15:0] cur_coef;

    always @(*) begin
        case (in_j)
            2'd0: begin cur_x = x0; cur_pre = cfg_pre[15:0];  end
            2'd1: begin cur_x = x1; cur_pre = cfg_pre[31:16]; end
            default: begin cur_x = x2; cur_pre = cfg_pre[47:32]; end
        endcase
        case (out_i)
            2'd0:    cur_post = cfg_post[15:0];
            2'd1:    cur_post = cfg_post[31:16];
            default: cur_post = cfg_post[47:32];
        endcase
        case ({out_i, in_j})
            4'b00_00: cur_coef = cfg_coef[15:0];
            4'b00_01: cur_coef = cfg_coef[31:16];
            4'b00_10: cur_coef = cfg_coef[47:32];
            4'b01_00: cur_coef = cfg_coef[63:48];
            4'b01_01: cur_coef = cfg_coef[79:64];
            4'b01_10: cur_coef = cfg_coef[95:80];
            4'b10_00: cur_coef = cfg_coef[111:96];
            4'b10_01: cur_coef = cfg_coef[127:112];
            default:  cur_coef = cfg_coef[143:128];
        endcase
    end

    wire signed [16:0] a_val   = $signed({9'd0, cur_x}) + $signed({cur_pre[15], cur_pre});
    wire signed [32:0] prod    = a_val * cur_coef;
    wire signed [34:0] prod_e  = {{2{prod[32]}}, prod};
    wire signed [34:0] acc_b   = (in_j == 2'd0) ? 35'sd2048 : acc;
    wire signed [34:0] acc_nxt = acc_b + prod_e;
    wire signed [34:0] t_val   = (acc_nxt >>> 12) + $signed({{19{cur_post[15]}}, cur_post});
    wire [7:0]         y_clamp = (t_val < 35'sd0)   ? 8'd0   :
                                 (t_val > 35'sd255) ? 8'd255 : t_val[7:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st       <= ST_IN;
            in_cnt   <= 2'd0;
            out_i    <= 2'd0;
            in_j     <= 2'd0;
            pix_last <= 1'b0;
            x0       <= 8'd0;
            x1       <= 8'd0;
            x2       <= 8'd0;
            acc      <= 35'sd0;
            y0       <= 8'd0;
            y1       <= 8'd0;
            y2       <= 8'd0;
            m_data   <= 8'd0;
            m_last   <= 1'b0;
            m_valid  <= 1'b0;
        end else if (flush) begin
            st       <= ST_IN;
            in_cnt   <= 2'd0;
            out_i    <= 2'd0;
            in_j     <= 2'd0;
            pix_last <= 1'b0;
            m_valid  <= 1'b0;
            m_last   <= 1'b0;
        end else begin
            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end

            case (st)
                ST_IN: begin
                    if (in_fire) begin
                        case (in_cnt)
                            2'd0: begin x0 <= s_data; in_cnt <= 2'd1; end
                            2'd1: begin x1 <= s_data; in_cnt <= 2'd2; end
                            default: begin
                                x2       <= s_data;
                                pix_last <= s_last;
                                in_cnt   <= 2'd0;
                                out_i    <= 2'd0;
                                in_j     <= 2'd0;
                                st       <= ST_CALC;
                            end
                        endcase
                    end
                end

                ST_CALC: begin
                    acc <= acc_nxt;
                    if (in_j == 2'd2) begin
                        in_j <= 2'd0;
                        case (out_i)
                            2'd0: y0 <= y_clamp;
                            2'd1: y1 <= y_clamp;
                            default: y2 <= y_clamp;
                        endcase
                        if (out_i == 2'd2) begin
                            out_i <= 2'd0;
                            st    <= ST_OUT;
                        end else begin
                            out_i <= out_i + 2'd1;
                        end
                    end else begin
                        in_j <= in_j + 2'd1;
                    end
                end

                ST_OUT: begin
                    if (out_can_take) begin
                        case (out_i)
                            2'd0: m_data <= y0;
                            2'd1: m_data <= y1;
                            default: m_data <= y2;
                        endcase
                        m_valid <= 1'b1;
                        if (out_i == 2'd2) begin
                            m_last <= pix_last;
                            out_i  <= 2'd0;
                            st     <= ST_IN;
                        end else begin
                            m_last <= 1'b0;
                            out_i  <= out_i + 2'd1;
                        end
                    end
                end

                default: st <= ST_IN;
            endcase
        end
    end
endmodule

`default_nettype wire

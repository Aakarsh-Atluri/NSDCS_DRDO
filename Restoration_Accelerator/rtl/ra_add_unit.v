// =============================================================================
// ra_add_unit.v - Bit-exact Restoration Accelerator scaled residual / skip adder
// Matches reference integer model and scaled-add spec:
//   s = (sext(a) <<< cfg_sa) + (sext(b) <<< cfg_sb)
//   r = (cfg_shr > 0) ? ((s + (1 << (cfg_shr - 1))) >>> cfg_shr) : (s <<< cfg_shl)
//   y = sat8(r); if (cfg_relu && y < 0) y = 0;
// Stream protocol: 2 input bytes per element (byte 0 = a, byte 1 = b) -> 1 byte y.
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_add_unit (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,
    input  wire       flush,

    input  wire [2:0] cfg_sa,
    input  wire [2:0] cfg_sb,
    input  wire [2:0] cfg_shr,
    input  wire [2:0] cfg_shl,
    input  wire       cfg_relu,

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
    reg               have_a;
    reg signed [7:0]  reg_a;

    wire out_can_take = !m_valid || m_ready;
    assign s_ready = en && (!have_a || out_can_take);
    assign busy    = have_a || m_valid;

    wire in_fire = s_valid && s_ready;

    // Combinational bit-exact arithmetic
    wire signed [7:0]  in_b   = s_data;
    wire signed [23:0] a_ext  = {{16{reg_a[7]}}, reg_a};
    wire signed [23:0] b_ext  = {{16{in_b[7]}},  in_b};
    wire signed [23:0] a_sh   = a_ext <<< cfg_sa;
    wire signed [23:0] b_sh   = b_ext <<< cfg_sb;
    wire signed [23:0] sum_ab = a_sh + b_sh;

    wire signed [23:0] rnd_add = (cfg_shr > 3'd0) ? (24'sd1 <<< (cfg_shr - 3'd1)) : 24'sd0;
    wire signed [23:0] scaled  = (cfg_shr > 3'd0) ? ((sum_ab + rnd_add) >>> cfg_shr)
                                                  : (sum_ab <<< cfg_shl);

    reg [7:0] sat_val;
    always @(*) begin
        if (scaled > 24'sd127)
            sat_val = 8'd127;
        else if (scaled < -24'sd128)
            sat_val = 8'h80;
        else
            sat_val = scaled[7:0];

        if (cfg_relu && sat_val[7])
            sat_val = 8'd0;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            have_a  <= 1'b0;
            reg_a   <= 8'sd0;
            m_data  <= 8'd0;
            m_last  <= 1'b0;
            m_valid <= 1'b0;
        end else if (flush) begin
            have_a  <= 1'b0;
            m_valid <= 1'b0;
            m_last  <= 1'b0;
        end else begin
            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end
            if (in_fire) begin
                if (!have_a) begin
                    reg_a  <= s_data;
                    have_a <= 1'b1;
                end else begin
                    m_data  <= sat_val;
                    m_last  <= s_last;
                    m_valid <= 1'b1;
                    have_a  <= 1'b0;
                end
            end
        end
    end
endmodule

`default_nettype wire

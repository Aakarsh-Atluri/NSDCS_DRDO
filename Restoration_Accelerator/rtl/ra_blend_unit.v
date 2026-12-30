// =============================================================================
// ra_blend_unit.v - Bit-exact Restoration Accelerator convex recurrent state updater
// Matches reference integer model and convex-blend spec:
//   h = sat8(hw + ((z * (c - hw) + 128) >>> 8))
//   hw, c: signed INT8; z: unsigned UINT8 (0..255 representing z/256)
// Stream protocol: 3 input bytes per element (hw, z, c) -> 1 output byte h.
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_blend_unit (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,
    input  wire       flush,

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
    reg [1:0]         phase;     // 0: expect hw, 1: expect z, 2: expect c
    reg signed [7:0]  reg_hw;
    reg [7:0]         reg_z;

    wire out_can_take = !m_valid || m_ready;
    assign s_ready = en && ((phase != 2'd2) || out_can_take);
    assign busy    = (phase != 2'd0) || m_valid;

    wire in_fire = s_valid && s_ready;

    // Bit-exact convex blend
    wire signed [7:0]  in_c = s_data;
    wire signed [8:0]  diff = $signed({in_c[7], in_c}) - $signed({reg_hw[7], reg_hw});
    wire signed [18:0] prod = $signed({1'b0, reg_z}) * diff + 19'sd128;
    wire signed [10:0] sum  = $signed({{3{reg_hw[7]}}, reg_hw}) + (prod >>> 8);

    wire [7:0] blend_out = (sum > 11'sd127)  ? 8'd127 :
                           (sum < -11'sd128) ? 8'h80  : sum[7:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            phase   <= 2'd0;
            reg_hw  <= 8'sd0;
            reg_z   <= 8'd0;
            m_data  <= 8'd0;
            m_last  <= 1'b0;
            m_valid <= 1'b0;
        end else if (flush) begin
            phase   <= 2'd0;
            m_valid <= 1'b0;
            m_last  <= 1'b0;
        end else begin
            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end
            if (in_fire) begin
                case (phase)
                    2'd0: begin
                        reg_hw <= s_data;
                        phase  <= 2'd1;
                    end
                    2'd1: begin
                        reg_z  <= s_data;
                        phase  <= 2'd2;
                    end
                    default: begin
                        m_data  <= blend_out;
                        m_last  <= s_last;
                        m_valid <= 1'b1;
                        phase   <= 2'd0;
                    end
                endcase
            end
        end
    end
endmodule

`default_nettype wire

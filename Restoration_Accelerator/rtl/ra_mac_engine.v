// =============================================================================
// ra_mac_engine.v - 4-lane INT8 Conv / ConvT MAC engine with elastic skip
// Pure standard-cell ASIC RTL (SCL 180 nm safe, zero SRAM/DSP/FPGA primitives).
//
// Features:
//   - 256-byte on-chip Weight Bank (4 output channels x 64 taps)
//     Loadable via SPI (2 bytes/write) OR fast 8-bit stream (mode 7, w_stream=1)
//   - Submode 0 (cfg_w_stream=0, K=1..64): Weight-stationary, 4 INT8 MACs/cycle
//   - Submode 1 (cfg_w_stream=1, K=1..4095): Arbitrary-K streaming-weight mode
//     (x[k], w0[k], ..., w_{pe-1}[k]) for deep 3x3 layers (Cin up to 64 -> K=576)
//   - Elastic candidate skip (cfg_elastic_en=1): 1-byte en header per pixel;
//     en==0 skips all K MACs (0 mult activity) and emits pe_active zero bytes
//   - Bit-exact Restoration Network PPU: 32-bit bias + round-half-up SHR + sat8 + ReLU
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_mac_engine (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire               load_w_en,     // 1 when mode==7 && w_stream==1
    input  wire               flush,

    // Configuration
    input  wire               cfg_w_stream,  // 0: weight-stationary (K<=64), 1: interleaved stream
    input  wire               cfg_elastic_en,// 1: 1-byte en flag precedes each pixel
    input  wire               cfg_relu,
    input  wire [11:0]        cfg_k,         // taps per pixel (1..4095)
    input  wire [3:0]         cfg_shr,       // round-half-up right shift (0..15)
    input  wire [2:0]         cfg_pe_active, // active output channels (1..4)
    input  wire signed [31:0] cfg_bias0,
    input  wire signed [31:0] cfg_bias1,
    input  wire signed [31:0] cfg_bias2,
    input  wire signed [31:0] cfg_bias3,

    // SPI weight-bank write interface (writes 2 bytes per transaction)
    input  wire               spi_w_we,
    input  wire [7:0]         spi_w_addr,
    input  wire [15:0]        spi_w_data,
    input  wire               spi_w_ptr_set, // reset stream write pointer to spi_w_addr

    // Input byte stream
    input  wire [7:0]         s_data,
    input  wire               s_last,
    input  wire               s_valid,
    output wire               s_ready,

    // Output byte stream
    output reg  [7:0]         m_data,
    output reg                m_last,
    output reg                m_valid,
    input  wire               m_ready,

    // Telemetry & status
    output reg                stat_act_pulse,
    output reg                stat_skip_pulse,
    output wire               busy
);
    localparam [2:0] ST_START  = 3'd0;
    localparam [2:0] ST_STAT   = 3'd1;
    localparam [2:0] ST_STRM_X = 3'd2;
    localparam [2:0] ST_STRM_W = 3'd3;
    localparam [2:0] ST_EMIT   = 3'd4;

    reg [2:0]         st;
    reg [7:0]         w_bank [0:255];        // w_bank[{k[5:0], lane[1:0]}]
    reg [7:0]         w_strm_ptr;

    reg [11:0]        k_cnt;
    reg [1:0]         sub_cnt;               // lane index 0..3 during ST_STRM_W
    reg [1:0]         emit_cnt;
    reg               skip_flag;
    reg               pix_last;
    reg signed [7:0]  x_reg;

    reg signed [31:0] acc0, acc1, acc2, acc3;

    wire [11:0] k_lim  = (cfg_k == 12'd0) ? 12'd1 : cfg_k;
    wire [2:0]  pe_lim = (cfg_pe_active == 3'd0) ? 3'd1 :
                         (cfg_pe_active > 3'd4)  ? 3'd4 : cfg_pe_active;
    wire [1:0]  pe_last_idx = pe_lim[1:0] - 2'd1; // works for 1..3; handle 4 below
    wire [2:0]  pe_last_3   = pe_lim - 3'd1;

    wire out_can_take = !m_valid || m_ready;

    assign s_ready = load_w_en ? 1'b1 :
                     (en && (st != ST_EMIT));
    assign busy    = (st != ST_START) || m_valid;

    wire in_fire     = s_valid && s_ready && !load_w_en;
    wire w_load_fire = s_valid && load_w_en;

    // -------------------------------------------------------------------------
    // 4 parallel signed 8x8 multipliers (reused across stationary & stream modes)
    // -------------------------------------------------------------------------
    wire [5:0] k_idx = (st == ST_START) ? 6'd0 : k_cnt[5:0];
    wire signed [7:0] w0_s = w_bank[{k_idx, 2'd0}];
    wire signed [7:0] w1_s = w_bank[{k_idx, 2'd1}];
    wire signed [7:0] w2_s = w_bank[{k_idx, 2'd2}];
    wire signed [7:0] w3_s = w_bank[{k_idx, 2'd3}];

    wire signed [7:0] in_s = s_data;

    // Stationary mode operands vs Streaming-weight mode operand (lane 0 shared)
    wire signed [7:0] mul0_a = (st == ST_STRM_W) ? in_s : w0_s;
    wire signed [7:0] mul0_b = (st == ST_STRM_W) ? x_reg : in_s;

    wire signed [15:0] prod0 = mul0_a * mul0_b;
    wire signed [15:0] prod1 = w1_s * in_s;
    wire signed [15:0] prod2 = w2_s * in_s;
    wire signed [15:0] prod3 = w3_s * in_s;

    wire signed [31:0] prod0_ext = {{16{prod0[15]}}, prod0};
    wire signed [31:0] prod1_ext = {{16{prod1[15]}}, prod1};
    wire signed [31:0] prod2_ext = {{16{prod2[15]}}, prod2};
    wire signed [31:0] prod3_ext = {{16{prod3[15]}}, prod3};

    // -------------------------------------------------------------------------
    // Bit-exact Restoration Network quantizer: round-half-up right shift + sat8 + ReLU
    // -------------------------------------------------------------------------
    reg signed [31:0] cur_acc;
    always @(*) begin
        case (emit_cnt)
            2'd0:    cur_acc = acc0;
            2'd1:    cur_acc = acc1;
            2'd2:    cur_acc = acc2;
            default: cur_acc = acc3;
        endcase
    end

    wire signed [32:0] acc_ext = {cur_acc[31], cur_acc};
    wire signed [32:0] rnd_val = (cfg_shr > 4'd0) ? (33'sd1 <<< (cfg_shr - 4'd1)) : 33'sd0;
    wire signed [32:0] q_shift = (cfg_shr > 4'd0) ? ((acc_ext + rnd_val) >>> cfg_shr) : acc_ext;

    reg [7:0] q_byte;
    always @(*) begin
        if (skip_flag) begin
            q_byte = 8'd0;
        end else begin
            if (q_shift > 33'sd127)
                q_byte = 8'd127;
            else if (q_shift < -33'sd128)
                q_byte = 8'h80;
            else
                q_byte = q_shift[7:0];

            if (cfg_relu && q_byte[7])
                q_byte = 8'd0;
        end
    end

    // Keep unused warning clean
    wire [1:0] unused_pe_last_idx = pe_last_idx;

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st              <= ST_START;
            w_strm_ptr      <= 8'd0;
            k_cnt           <= 12'd0;
            sub_cnt         <= 2'd0;
            emit_cnt        <= 2'd0;
            skip_flag       <= 1'b0;
            pix_last        <= 1'b0;
            x_reg           <= 8'sd0;
            acc0            <= 32'sd0;
            acc1            <= 32'sd0;
            acc2            <= 32'sd0;
            acc3            <= 32'sd0;
            m_data          <= 8'd0;
            m_last          <= 1'b0;
            m_valid         <= 1'b0;
            stat_act_pulse  <= 1'b0;
            stat_skip_pulse <= 1'b0;
            for (i = 0; i < 256; i = i + 1)
                w_bank[i] <= 8'd0;
        end else begin
            stat_act_pulse  <= 1'b0;
            stat_skip_pulse <= 1'b0;

            // Weight bank writes (SPI or fast stream load)
            if (spi_w_ptr_set) begin
                w_strm_ptr <= spi_w_addr;
            end
            if (spi_w_we) begin
                w_bank[spi_w_addr]         <= spi_w_data[7:0];
                w_bank[spi_w_addr + 8'd1]  <= spi_w_data[15:8];
            end else if (w_load_fire) begin
                w_bank[w_strm_ptr] <= s_data;
                w_strm_ptr         <= w_strm_ptr + 8'd1;
            end

            if (flush) begin
                st        <= ST_START;
                k_cnt     <= 12'd0;
                sub_cnt   <= 2'd0;
                emit_cnt  <= 2'd0;
                skip_flag <= 1'b0;
                pix_last  <= 1'b0;
                m_valid   <= 1'b0;
                m_last    <= 1'b0;
            end else begin
                if (m_valid && m_ready) begin
                    m_valid <= 1'b0;
                end

                case (st)
                    ST_START: begin
                        if (in_fire) begin
                            if (cfg_elastic_en) begin
                                if (s_data[0] == 1'b0) begin
                                    // Elastic skip: bypass all K MACs
                                    skip_flag       <= 1'b1;
                                    pix_last        <= s_last;
                                    emit_cnt        <= 2'd0;
                                    stat_skip_pulse <= 1'b1;
                                    st              <= ST_EMIT;
                                end else begin
                                    skip_flag <= 1'b0;
                                    k_cnt     <= 12'd0;
                                    sub_cnt   <= 2'd0;
                                    st        <= cfg_w_stream ? ST_STRM_X : ST_STAT;
                                end
                            end else if (!cfg_w_stream) begin
                                // Weight-stationary tap k=0 directly
                                skip_flag <= 1'b0;
                                acc0      <= cfg_bias0 + prod0_ext;
                                acc1      <= cfg_bias1 + prod1_ext;
                                acc2      <= cfg_bias2 + prod2_ext;
                                acc3      <= cfg_bias3 + prod3_ext;
                                if (k_lim == 12'd1) begin
                                    pix_last       <= s_last;
                                    emit_cnt       <= 2'd0;
                                    stat_act_pulse <= 1'b1;
                                    st             <= ST_EMIT;
                                end else begin
                                    k_cnt <= 12'd1;
                                    st    <= ST_STAT;
                                end
                            end else begin
                                // Streaming-weight mode: byte 0 is x[0]
                                skip_flag <= 1'b0;
                                x_reg     <= s_data;
                                k_cnt     <= 12'd0;
                                sub_cnt   <= 2'd0;
                                st        <= ST_STRM_W;
                            end
                        end
                    end

                    ST_STAT: begin
                        if (in_fire) begin
                            if (k_cnt == 12'd0) begin
                                acc0 <= cfg_bias0 + prod0_ext;
                                acc1 <= cfg_bias1 + prod1_ext;
                                acc2 <= cfg_bias2 + prod2_ext;
                                acc3 <= cfg_bias3 + prod3_ext;
                            end else begin
                                acc0 <= acc0 + prod0_ext;
                                acc1 <= acc1 + prod1_ext;
                                acc2 <= acc2 + prod2_ext;
                                acc3 <= acc3 + prod3_ext;
                            end

                            if (k_cnt == k_lim - 12'd1) begin
                                pix_last       <= s_last;
                                emit_cnt       <= 2'd0;
                                stat_act_pulse <= 1'b1;
                                st             <= ST_EMIT;
                            end else begin
                                k_cnt <= k_cnt + 12'd1;
                            end
                        end
                    end

                    ST_STRM_X: begin
                        if (in_fire) begin
                            x_reg   <= s_data;
                            sub_cnt <= 2'd0;
                            st      <= ST_STRM_W;
                        end
                    end

                    ST_STRM_W: begin
                        if (in_fire) begin
                            case (sub_cnt)
                                2'd0: acc0 <= ((k_cnt == 12'd0) ? cfg_bias0 : acc0) + prod0_ext;
                                2'd1: acc1 <= ((k_cnt == 12'd0) ? cfg_bias1 : acc1) + prod0_ext;
                                2'd2: acc2 <= ((k_cnt == 12'd0) ? cfg_bias2 : acc2) + prod0_ext;
                                2'd3: acc3 <= ((k_cnt == 12'd0) ? cfg_bias3 : acc3) + prod0_ext;
                            endcase

                            if ({1'b0, sub_cnt} == pe_last_3) begin
                                sub_cnt <= 2'd0;
                                if (k_cnt == k_lim - 12'd1) begin
                                    pix_last       <= s_last;
                                    emit_cnt       <= 2'd0;
                                    stat_act_pulse <= 1'b1;
                                    st             <= ST_EMIT;
                                end else begin
                                    k_cnt <= k_cnt + 12'd1;
                                    st    <= ST_STRM_X;
                                end
                            end else begin
                                sub_cnt <= sub_cnt + 2'd1;
                            end
                        end
                    end

                    ST_EMIT: begin
                        if (out_can_take) begin
                            m_data  <= q_byte;
                            m_valid <= 1'b1;
                            if ({1'b0, emit_cnt} == pe_last_3) begin
                                m_last   <= pix_last;
                                emit_cnt <= 2'd0;
                                st       <= ST_START;
                            end else begin
                                m_last   <= 1'b0;
                                emit_cnt <= emit_cnt + 2'd1;
                            end
                        end
                    end

                    default: st <= ST_START;
                endcase
            end
        end
    end
endmodule

`default_nettype wire

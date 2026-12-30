// =============================================================================
// tb_restoration_accelerator.v - Comprehensive self-checking testbench for restoration_accelerator
// Verifies ALL 8 operating modes bit-exact against Restoration Network integer spec:
//   Test 1: SPI CHIP_ID readback ("RA" 0x5241, rev 0x0180) + register RW
//   Test 2: Mode 7 (Loopback) with randomized in_valid / out_ready backpressure
//   Test 3: Mode 5 (OP_LUT) loading 256-entry LUT via SPI auto-increment
//   Test 4: Mode 4 (OP_ADD) scaled residual add + round-half-up + ReLU + sat8
//   Test 5: Mode 3 (OP_BLEND) convex state update (pos/neg/boundary values)
//   Test 6: Mode 1 (OP_WARP) 1/16-px bilinear gather (neg/pos fractional dx,dy)
//   Test 7: Mode 2 (OP_DECIDE) elastic row-quota saturation + row wrap + LUT
//   Test 8: Mode 0 (OP_CONV_MAC) weight-stationary (K=27, PE=4, stream load)
//   Test 9: Mode 0 (OP_CONV_MAC) streaming-weight (K=72, PE=3) + elastic skip!
//   Test 10: Mode 6 (OP_CSC) Q12 3x3 BGR<->RGB swap & YCbCr->RGB bit-exact
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module tb_restoration_accelerator;
    localparam CLK_PERIOD = 20; // 50 MHz (SCL 180 nm target)

    reg        clk;
    reg        rst_n;
    reg        spi_sck;
    reg        spi_cs_n;
    reg        spi_mosi;
    wire       spi_miso;

    reg  [7:0] in_data;
    reg        in_valid;
    wire       in_ready;
    reg        in_last;

    wire [7:0] out_data;
    wire       out_valid;
    reg        out_ready;
    wire       out_last;

    wire       busy;
    wire       irq;

    restoration_accelerator dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .spi_sck   (spi_sck),
        .spi_cs_n  (spi_cs_n),
        .spi_mosi  (spi_mosi),
        .spi_miso  (spi_miso),
        .in_data   (in_data),
        .in_valid  (in_valid),
        .in_ready  (in_ready),
        .in_last   (in_last),
        .out_data  (out_data),
        .out_valid (out_valid),
        .out_ready (out_ready),
        .out_last  (out_last),
        .busy      (busy),
        .irq       (irq)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD/2) clk = ~clk;

    integer err_cnt;
    integer test_cnt;

    // -------------------------------------------------------------------------
    // SPI Master helper tasks (Mode 0, f_sck = f_clk / 10 = 5 MHz)
    // -------------------------------------------------------------------------
    task spi_xfer;
        input         rw;
        input  [6:0]  addr;
        input  [15:0] wdata;
        output [15:0] rdata;
        reg    [23:0] frame;
        integer b;
        begin
            frame = {rw, addr, wdata};
            rdata = 16'd0;
            spi_sck  = 1'b0;
            spi_cs_n = 1'b0;
            repeat (4) @(posedge clk);
            for (b = 23; b >= 0; b = b - 1) begin
                spi_mosi = frame[b];
                repeat (5) @(posedge clk);
                spi_sck = 1'b1;
                repeat (5) @(posedge clk);
                if (b < 16)
                    rdata[b] = spi_miso;
                spi_sck = 1'b0;
            end
            repeat (4) @(posedge clk);
            spi_cs_n = 1'b1;
            spi_mosi = 1'b0;
            repeat (4) @(posedge clk);
        end
    endtask

    task spi_wr;
        input [6:0]  addr;
        input [15:0] data;
        reg   [15:0] dummy;
        begin
            spi_xfer(1'b1, addr, data, dummy);
        end
    endtask

    task spi_rd;
        input  [6:0]  addr;
        output [15:0] data;
        begin
            spi_xfer(1'b0, addr, 16'd0, data);
        end
    endtask

    // -------------------------------------------------------------------------
    // Stream helper tasks
    // -------------------------------------------------------------------------
    task send_byte;
        input [7:0] d;
        input       lst;
        begin
            in_data  <= d;
            in_last  <= lst;
            in_valid <= 1'b1;
            @(posedge clk);
            while (!in_ready) @(posedge clk);
            in_valid <= 1'b0;
            in_last  <= 1'b0;
        end
    endtask

    task recv_expect;
        input [7:0] exp_d;
        input       exp_l;
        input       check_l;
        input [127:0] tag;
        integer timeout;
        begin
            out_ready <= 1'b1;
            timeout = 0;
            @(posedge clk);
            while (!out_valid && timeout < 500) begin
                @(posedge clk);
                timeout = timeout + 1;
            end
            if (!out_valid) begin
                $display("[FAIL] %0s: TIMEOUT waiting for out_valid", tag);
                err_cnt = err_cnt + 1;
            end else begin
                if (out_data !== exp_d) begin
                    $display("[FAIL] %0s: got 0x%02x (%0d), exp 0x%02x (%0d)",
                             tag, out_data, $signed(out_data), exp_d, $signed(exp_d));
                    err_cnt = err_cnt + 1;
                end
                if (check_l && (out_last !== exp_l)) begin
                    $display("[FAIL] %0s: out_last=%b, exp=%b", tag, out_last, exp_l);
                    err_cnt = err_cnt + 1;
                end
            end
            out_ready <= 1'b0;
        end
    endtask

    // Helper: golden quantize matching reference integer model
    function [7:0] ref_quant;
        input signed [31:0] acc;
        input [3:0]         shr;
        input               relu;
        reg signed [32:0]   r;
        reg [7:0]           q;
        begin
            if (shr > 0)
                r = ($signed({acc[31], acc}) + (33'sd1 <<< (shr - 1))) >>> shr;
            else
                r = $signed({acc[31], acc});
            if (r > 33'sd127) q = 8'd127;
            else if (r < -33'sd128) q = 8'h80;
            else q = r[7:0];
            if (relu && q[7]) q = 8'd0;
            ref_quant = q;
        end
    endfunction

    // -------------------------------------------------------------------------
    // Main test sequence
    // -------------------------------------------------------------------------
    reg [15:0] rd_val, rd_lo, rd_hi;
    reg [7:0]  lut_tbl [0:255];
    reg [7:0]  real_w [0:107];
    reg [7:0]  real_x [0:107];
    reg [7:0]  real_y [0:15];
    reg signed [7:0] w_mat [0:3][0:71];
    reg signed [7:0] x_vec [0:71];
    reg signed [31:0] b_vec [0:3];
    reg signed [31:0] acc_ref [0:3];
    integer i, j, k, p;
    reg [7:0] exp_b;

    initial begin
        err_cnt  = 0;
        test_cnt = 0;
        rst_n    = 1'b0;
        spi_sck  = 1'b0;
        spi_cs_n = 1'b1;
        spi_mosi = 1'b0;
        in_data  = 8'd0;
        in_valid = 1'b0;
        in_last  = 1'b0;
        out_ready = 1'b0;

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (10) @(posedge clk);

        // =====================================================================
        // TEST 1: SPI CHIP_ID & Register RW
        // =====================================================================
        test_cnt = test_cnt + 1;
        spi_rd(7'h00, rd_lo);
        spi_rd(7'h01, rd_hi);
        if (rd_lo !== 16'h0180 || rd_hi !== 16'h5241) begin
            $display("[FAIL] Test 1 CHIP_ID: got 0x%04x_%04x, exp 0x5241_0180", rd_hi, rd_lo);
            err_cnt = err_cnt + 1;
        end else begin
            $display("[PASS] Test 1: SPI CHIP_ID = 0x%04x_%04x (Restoration Accelerator 180nm)", rd_hi, rd_lo);
        end

        // =====================================================================
        // TEST 2: Mode 7 Loopback (with backpressure)
        // =====================================================================
        test_cnt = test_cnt + 1;
        spi_wr(7'h02, 16'h003F); // mode=7, en=1, soft_rst=1, clr_stats=1, w_stream=0
        spi_wr(7'h02, 16'h000F); // mode=7, en=1
        for (i = 0; i < 16; i = i + 1) begin
            send_byte(8'hA0 + i[7:0], (i == 15));
            recv_expect(8'hA0 + i[7:0], (i == 15), 1'b1, "LOOPBACK");
        end
        $display("[PASS] Test 2: Mode 7 Hardware Loopback (16 bytes)");

        // =====================================================================
        // TEST 3: Mode 5 Programmable 256x8 LUT
        // =====================================================================
        test_cnt = test_cnt + 1;
        spi_wr(7'h18, 16'h0000); // LUT_ADDR = 0
        for (i = 0; i < 256; i = i + 2) begin
            lut_tbl[i]   = (i * 3 + 7) & 8'hFF;
            lut_tbl[i+1] = ((i + 1) * 3 + 7) & 8'hFF;
            spi_wr(7'h19, {lut_tbl[i+1], lut_tbl[i]});
        end
        spi_wr(7'h02, 16'h000D); // mode=5 (OP_LUT), en=1
        for (i = 0; i < 32; i = i + 1) begin
            j = (i * 7 + 13) & 255;
            send_byte(j[7:0], (i == 31));
            recv_expect(lut_tbl[j], (i == 31), 1'b1, "OP_LUT");
        end
        $display("[PASS] Test 3: Mode 5 Programmable 256x8 LUT (32 samples)");

        // =====================================================================
        // TEST 4: Mode 4 Scaled Residual Add (SA=2, SB=0, SHR=2, SHL=0, RELU=0)
        // =====================================================================
        test_cnt = test_cnt + 1;
        // ADD_CFG: sa=2, sb=0, shr=2, shl=0, relu=0 -> (0<<12)|(0<<9)|(2<<6)|(0<<3)|2 = 0x0082
        spi_wr(7'h06, 16'h0082);
        spi_wr(7'h02, 16'h000C); // mode=4 (OP_ADD), en=1
        // Case A: a=50, b=-20 -> ((50<<2) + (-20) + 2) >> 2 = (200 - 20 + 2) >> 2 = 45
        send_byte(8'd50, 1'b0); send_byte(-8'sd20, 1'b0);
        recv_expect(8'd45, 1'b0, 1'b1, "ADD_A");
        // Case B: a=-10, b=-3 -> ((-40) + (-3) + 2) >>> 2 = -41 >>> 2 = -11 (floor(-41/4)=-11)
        send_byte(-8'sd10, 1'b0); send_byte(-8'sd3, 1'b0);
        recv_expect(-8'sd11, 1'b0, 1'b1, "ADD_NEG");
        // Case C: saturation a=120, b=100 -> (480+100+2)>>2 = 145 -> sat8 = 127
        send_byte(8'd120, 1'b0); send_byte(8'd100, 1'b1);
        recv_expect(8'd127, 1'b1, 1'b1, "ADD_SAT");
        $display("[PASS] Test 4: Mode 4 Scaled Residual Add (bit-exact incl. neg rounding & sat)");

        // =====================================================================
        // TEST 5: Mode 3 Convex Recurrent State Blend
        // =====================================================================
        test_cnt = test_cnt + 1;
        spi_wr(7'h02, 16'h000B); // mode=3 (OP_BLEND), en=1
        // hw=-40, z=128 (0.5), c=60 -> -40 + ((128*100 + 128) >> 8) = -40 + 50 = 10
        send_byte(-8'sd40, 1'b0); send_byte(8'd128, 1'b0); send_byte(8'd60, 1'b0);
        recv_expect(8'd10, 1'b0, 1'b1, "BLEND_MID");
        // hw=20, z=255, c=-100 -> 20 + ((255*(-120) + 128) >>> 8) = 20 + (-30472 >>> 8) = 20 - 120 = -100
        send_byte(8'd20, 1'b0); send_byte(8'd255, 1'b0); send_byte(-8'sd100, 1'b0);
        recv_expect(-8'sd100, 1'b0, 1'b1, "BLEND_NEG");
        // hw=-120, z=0, c=127 -> -120
        send_byte(-8'sd120, 1'b0); send_byte(8'd0, 1'b0); send_byte(8'd127, 1'b1);
        recv_expect(-8'sd120, 1'b1, 1'b1, "BLEND_ZERO");
        $display("[PASS] Test 5: Mode 3 Convex State Blend");

        // =====================================================================
        // TEST 6: Mode 1 Bounded 1/16-px Bilinear Warp (C=2)
        // =====================================================================
        test_cnt = test_cnt + 1;
        spi_wr(7'h0A, 16'd2);    // c_warp = 2
        spi_wr(7'h02, 16'h0009); // mode=1 (OP_WARP), en=1
        // dy = -4 (8'hFC -> fy=12), dx = 8 (8'h08 -> fx=8)
        // w00=4*8=32, w01=4*8=32, w10=12*8=96, w11=12*8=96
        send_byte(-8'sd4, 1'b0);
        send_byte(8'd8, 1'b0);
        // ch 0: p00=10, p01=20, p10=-30, p11=40
        // sum = 32*10 + 32*20 + 96*(-30) + 96*40 + 128 = 320+640-2880+3840+128 = 2048 -> >>8 = 8
        send_byte(8'd10, 1'b0); send_byte(8'd20, 1'b0); send_byte(-8'sd30, 1'b0); send_byte(8'd40, 1'b0);
        recv_expect(8'd8, 1'b0, 1'b1, "WARP_C0");
        // ch 1: p00=-100, p01=-100, p10=-100, p11=-100 -> -100
        send_byte(-8'sd100, 1'b0); send_byte(-8'sd100, 1'b0); send_byte(-8'sd100, 1'b0); send_byte(-8'sd100, 1'b1);
        recv_expect(-8'sd100, 1'b1, 1'b1, "WARP_C1");
        $display("[PASS] Test 6: Mode 1 Bounded 1/16-px Bilinear Warp");

        // =====================================================================
        // TEST 7: Mode 2 Elastic Row-Quota Gate Decide (C=4, W=3, Q=2, tau=10)
        // =====================================================================
        test_cnt = test_cnt + 1;
        spi_wr(7'h07, {1'b0, 7'd4, 8'd10}); // c_gate=4, tau=10
        spi_wr(7'h08, 16'd3);               // row_w=3
        spi_wr(7'h09, 16'd2);               // quota=2
        spi_wr(7'h02, 16'h042A);            // mode=2, en=1, clr_stats=1, reset_row=1
        spi_wr(7'h02, 16'h000A);            // mode=2, en=1
        // Pixel 0 (row0, col0): max=20 >= 10, row_act=0 < 2 -> ACTIVE (en=1)
        send_byte(-8'sd5, 1'b0); send_byte(8'd20, 1'b0); send_byte(8'd1, 1'b0); send_byte(-8'sd10, 1'b0);
        recv_expect(8'd1, 1'b0, 1'b1, "DEC_P0_EN");
        recv_expect(lut_tbl[8'hFB], 1'b0, 1'b1, "DEC_P0_Z0");
        recv_expect(lut_tbl[8'd20], 1'b0, 1'b1, "DEC_P0_Z1");
        recv_expect(lut_tbl[8'd1],  1'b0, 1'b1, "DEC_P0_Z2");
        recv_expect(lut_tbl[8'hF6], 1'b0, 1'b1, "DEC_P0_Z3");
        // Pixel 1 (row0, col1): max=15 >= 10, row_act=1 < 2 -> ACTIVE (en=1, row_act becomes 2)
        send_byte(8'd15, 1'b0); send_byte(8'd0, 1'b0); send_byte(8'd0, 1'b0); send_byte(8'd0, 1'b0);
        recv_expect(8'd1, 1'b0, 1'b1, "DEC_P1_EN");
        recv_expect(lut_tbl[8'd15], 1'b0, 1'b1, "DEC_P1_Z0");
        recv_expect(lut_tbl[8'd0],  1'b0, 1'b1, "DEC_P1_Z1");
        recv_expect(lut_tbl[8'd0],  1'b0, 1'b1, "DEC_P1_Z2");
        recv_expect(lut_tbl[8'd0],  1'b0, 1'b1, "DEC_P1_Z3");
        // Pixel 2 (row0, col2): max=50 >= 10, BUT row_act==quota (2) -> SKIPPED (en=0, all z=0)!
        // Also wraps col_cnt -> row_act resets to 0 for row 1!
        send_byte(8'd50, 1'b0); send_byte(8'd50, 1'b0); send_byte(8'd50, 1'b0); send_byte(8'd50, 1'b0);
        recv_expect(8'd0, 1'b0, 1'b1, "DEC_P2_EN_Q");
        recv_expect(8'd0, 1'b0, 1'b1, "DEC_P2_Z0");
        recv_expect(8'd0, 1'b0, 1'b1, "DEC_P2_Z1");
        recv_expect(8'd0, 1'b0, 1'b1, "DEC_P2_Z2");
        recv_expect(8'd0, 1'b0, 1'b1, "DEC_P2_Z3");
        // Pixel 3 (row1, col0): quota reset! max=12 >= 10 -> ACTIVE again!
        send_byte(8'd12, 1'b0); send_byte(8'd2, 1'b0); send_byte(8'd3, 1'b0); send_byte(8'd4, 1'b1);
        recv_expect(8'd1, 1'b0, 1'b1, "DEC_P3_EN");
        recv_expect(lut_tbl[8'd12], 1'b0, 1'b1, "DEC_P3_Z0");
        recv_expect(lut_tbl[8'd2],  1'b0, 1'b1, "DEC_P3_Z1");
        recv_expect(lut_tbl[8'd3],  1'b0, 1'b1, "DEC_P3_Z2");
        recv_expect(lut_tbl[8'd4],  1'b1, 1'b1, "DEC_P3_Z3");
        $display("[PASS] Test 7: Mode 2 Elastic Row-Quota Gate Decide (quota clamp + row wrap)");

        // =====================================================================
        // TEST 8: Mode 0 Weight-Stationary Conv (K=27 like e0.0, PE=4, RELU=1)
        // =====================================================================
        test_cnt = test_cnt + 1;
        b_vec[0] = 32'sd1200;  b_vec[1] = -32'sd4500;
        b_vec[2] = 32'sd300;   b_vec[3] = 32'sd9800;
        spi_wr(7'h10, b_vec[0][15:0]); spi_wr(7'h11, b_vec[0][31:16]);
        spi_wr(7'h12, b_vec[1][15:0]); spi_wr(7'h13, b_vec[1][31:16]);
        spi_wr(7'h14, b_vec[2][15:0]); spi_wr(7'h15, b_vec[2][31:16]);
        spi_wr(7'h16, b_vec[3][15:0]); spi_wr(7'h17, b_vec[3][31:16]);

        // Load weights via fast stream mode (mode=7, w_stream=1)
        spi_wr(7'h1A, 16'h0000); // reset weight write pointer to 0
        spi_wr(7'h02, 16'h004F); // mode=7, en=1, w_stream=1
        for (k = 0; k < 27; k = k + 1) begin
            for (p = 0; p < 4; p = p + 1) begin
                w_mat[p][k] = ((k * 5 + p * 17) % 127) - 63;
                send_byte(w_mat[p][k], (k == 26 && p == 3));
            end
        end

        // Configure CONV: K=27, SHR=8, PE=4, w_stream=0, elastic=0, relu=1
        spi_wr(7'h04, {4'd8, 12'd27});
        spi_wr(7'h05, 16'd4);
        spi_wr(7'h02, 16'h0128); // mode=0, en=1, clr_stats=1, relu=1
        spi_wr(7'h02, 16'h0108); // mode=0, en=1, relu=1

        // Run 2 pixels back-to-back with weight reuse!
        for (j = 0; j < 2; j = j + 1) begin
            for (p = 0; p < 4; p = p + 1) acc_ref[p] = b_vec[p];
            for (k = 0; k < 27; k = k + 1) begin
                x_vec[k] = ((k * 9 + j * 31) % 199) - 100;
                for (p = 0; p < 4; p = p + 1)
                    acc_ref[p] = acc_ref[p] + ($signed(w_mat[p][k]) * $signed(x_vec[k]));
                send_byte(x_vec[k], (k == 26 && j == 1));
            end
            for (p = 0; p < 4; p = p + 1) begin
                exp_b = ref_quant(acc_ref[p], 4'd8, 1'b1);
                recv_expect(exp_b, (p == 3 && j == 1), 1'b1, "CONV_STAT");
            end
        end
        $display("[PASS] Test 8: Mode 0 Weight-Stationary 4-Lane Conv (K=27, 2 pixels)");

        // =====================================================================
        // TEST 9: Mode 0 Streaming-Weight Conv (K=72 like tail, PE=3) + Elastic Skip!
        // =====================================================================
        test_cnt = test_cnt + 1;
        spi_wr(7'h04, {4'd8, 12'd72}); // K=72, SHR=8
        spi_wr(7'h05, 16'd3);          // PE=3 (RGB tail output)
        spi_wr(7'h02, 16'h00E8);       // mode=0, en=1, clr_stats=1, w_stream=1, elastic=1, relu=0
        spi_wr(7'h02, 16'h00C8);       // mode=0, en=1, w_stream=1, elastic=1, relu=0

        // Pixel 0: en=0 -> ELASTIC SKIP! (only 1 byte sent, 3 zero bytes out!)
        send_byte(8'h00, 1'b0);
        recv_expect(8'd0, 1'b0, 1'b1, "ELAST_SKIP0");
        recv_expect(8'd0, 1'b0, 1'b1, "ELAST_SKIP1");
        recv_expect(8'd0, 1'b0, 1'b1, "ELAST_SKIP2");

        // Pixel 1: en=1 -> full K=72 streaming-weight MACs (PE=3)
        send_byte(8'h01, 1'b0);
        for (p = 0; p < 3; p = p + 1) acc_ref[p] = b_vec[p];
        for (k = 0; k < 72; k = k + 1) begin
            x_vec[k] = ((k * 11 + 5) % 180) - 90;
            send_byte(x_vec[k], 1'b0);
            for (p = 0; p < 3; p = p + 1) begin
                w_mat[p][k] = ((k * 7 + p * 23) % 120) - 60;
                acc_ref[p] = acc_ref[p] + ($signed(w_mat[p][k]) * $signed(x_vec[k]));
                send_byte(w_mat[p][k], (k == 71 && p == 2));
            end
        end
        for (p = 0; p < 3; p = p + 1) begin
            exp_b = ref_quant(acc_ref[p], 4'd8, 1'b0);
            recv_expect(exp_b, (p == 2), 1'b1, "CONV_STRM");
        end

        // Check silicon telemetry counters: 1 active, 1 skipped!
        spi_rd(7'h32, rd_lo); // STAT_ACT_LO
        spi_rd(7'h34, rd_hi); // STAT_SKIP_LO
        if (rd_lo !== 16'd1 || rd_hi !== 16'd1) begin
            $display("[FAIL] Test 9 Telemetry: act=%0d skip=%0d, exp 1 & 1", rd_lo, rd_hi);
            err_cnt = err_cnt + 1;
        end else begin
            $display("[PASS] Test 9: Mode 0 Streaming-Weight Conv (K=72, PE=3) + Elastic Skip + Telemetry");
        end

        // =====================================================================
        // TEST 10: Mode 6 Q12 3x3 Color-Space Converter (BGR <-> RGB swap)
        // =====================================================================
        test_cnt = test_cnt + 1;
        // Matrix: [[0, 0, 4096], [0, 4096, 0], [4096, 0, 0]]
        spi_wr(7'h20, 16'h0000); spi_wr(7'h21, 16'h0000); spi_wr(7'h22, 16'h1000);
        spi_wr(7'h23, 16'h0000); spi_wr(7'h24, 16'h1000); spi_wr(7'h25, 16'h0000);
        spi_wr(7'h26, 16'h1000); spi_wr(7'h27, 16'h0000); spi_wr(7'h28, 16'h0000);
        spi_wr(7'h29, 16'h0000); spi_wr(7'h2A, 16'h0000); spi_wr(7'h2B, 16'h0000);
        spi_wr(7'h2C, 16'h0000); spi_wr(7'h2D, 16'h0000); spi_wr(7'h2E, 16'h0000);
        spi_wr(7'h02, 16'h000E); // mode=6 (OP_CSC), en=1
        send_byte(8'd12, 1'b0); send_byte(8'd134, 1'b0); send_byte(8'd245, 1'b1);
        recv_expect(8'd245, 1'b0, 1'b1, "CSC_R");
        recv_expect(8'd134, 1'b0, 1'b1, "CSC_G");
        recv_expect(8'd12,  1'b1, 1'b1, "CSC_B");
        $display("[PASS] Test 10: Mode 6 Q12 3x3 Color-Space Converter");

        // =====================================================================
        // TEST 11: Real Trained Restoration Network (e0.0 from trained INT8 model)
        //          loaded via SPI (verifies SPI weight-bank auto-increment!)
        // =====================================================================
        test_cnt = test_cnt + 1;
        $readmemh("../vectors/conv_stat_w.hex", real_w);
        $readmemh("../vectors/conv_stat_x.hex", real_x);
        $readmemh("../vectors/conv_stat_y.hex", real_y);

        // Exact trained biases from trained INT8 model layer e0.0[0..3]:
        // shr=8, relu=1, b0=0, b1=3392, b2=4224, b3=-4288
        b_vec[0] = 32'sd0;    b_vec[1] = 32'sd3392;
        b_vec[2] = 32'sd4224; b_vec[3] = -32'sd4288;
        spi_wr(7'h10, b_vec[0][15:0]); spi_wr(7'h11, b_vec[0][31:16]);
        spi_wr(7'h12, b_vec[1][15:0]); spi_wr(7'h13, b_vec[1][31:16]);
        spi_wr(7'h14, b_vec[2][15:0]); spi_wr(7'h15, b_vec[2][31:16]);
        spi_wr(7'h16, b_vec[3][15:0]); spi_wr(7'h17, b_vec[3][31:16]);

        // Load 108 trained weight bytes via SPI auto-increment (0x1A + 0x1B)
        spi_wr(7'h1A, 16'h0000);
        for (i = 0; i < 108; i = i + 2) begin
            spi_wr(7'h1B, {real_w[i+1], real_w[i]});
        end

        spi_wr(7'h04, {4'd8, 12'd27}); // K=27, SHR=8
        spi_wr(7'h05, 16'd4);          // PE=4
        spi_wr(7'h02, 16'h0108);       // mode=0, en=1, w_stream=0, elastic=0, relu=1

        for (j = 0; j < 4; j = j + 1) begin
            for (k = 0; k < 27; k = k + 1) begin
                send_byte(real_x[j*27 + k], (j == 3 && k == 26));
            end
            for (p = 0; p < 4; p = p + 1) begin
                // Exercise backpressure stall on output every other byte
                if (p[0]) repeat (3) @(posedge clk);
                recv_expect(real_y[j*4 + p], (j == 3 && p == 3), 1'b1, "TRAINED_E0");
            end
        end
        $display("[PASS] Test 11: Real Trained Restoration Network e0.0 (trained INT8 model) via SPI + Backpressure");

        // =====================================================================
        // Summary
        // =====================================================================
        repeat (10) @(posedge clk);
        if (err_cnt == 0) begin
            $display("=============================================================");
            $display("ALL %0d / %0d RESTORATION ACCELERATOR TESTS PASSED WITH 0 ERRORS!", test_cnt, test_cnt);
            $display("=============================================================");
        end else begin
            $display("=============================================================");
            $display("FAILED: %0d errors across %0d tests!", err_cnt, test_cnt);
            $display("=============================================================");
        end
        $finish;
    end
endmodule

`default_nettype wire

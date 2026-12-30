// =============================================================================
// ra_skid.v - Registered valid/ready skid buffer (ASIC standard-cell safe)
// Breaks all combinational paths between downstream m_ready and upstream s_ready.
// =============================================================================
`timescale 1ns / 1ps
`default_nettype none

module ra_skid #(
    parameter W = 9
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire [W-1:0] s_data,
    input  wire         s_valid,
    output wire         s_ready,
    output wire [W-1:0] m_data,
    output wire         m_valid,
    input  wire         m_ready
);
    reg [W-1:0] main_d;
    reg         main_v;
    reg [W-1:0] skid_d;
    reg         skid_v;

    assign s_ready = !skid_v;
    assign m_valid = main_v;
    assign m_data  = main_d;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            main_v <= 1'b0;
            skid_v <= 1'b0;
            main_d <= {W{1'b0}};
            skid_d <= {W{1'b0}};
        end else begin
            if (!main_v) begin
                if (s_valid) begin
                    main_d <= s_data;
                    main_v <= 1'b1;
                end
            end else if (m_ready) begin
                if (skid_v) begin
                    main_d <= skid_d;
                    main_v <= 1'b1;
                    skid_v <= 1'b0;
                end else if (s_valid) begin
                    main_d <= s_data;
                    main_v <= 1'b1;
                end else begin
                    main_v <= 1'b0;
                end
            end else begin
                // Downstream stalled while main_v is full: capture into skid once
                if (s_valid && !skid_v) begin
                    skid_d <= s_data;
                    skid_v <= 1'b1;
                end
            end
        end
    end
endmodule

`default_nettype wire

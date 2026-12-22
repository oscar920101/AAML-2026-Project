`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:56:36 PM
// Design Name: 
// Module Name: tag_block18b
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


// Two 256-deep halves, each with its own compare against cmp_i; index[8] picks
// the result (timing, 110 MHz: the 2:1 mux of the halves in front of one
// compare was a LUT level and a long net). match_o == (tag_o == cmp_i).
module tag_block18b(
    input clk,
    input write,
    input [8:0]index,
    input [17:0]tag_i,
    input [17:0]cmp_i,
    output match_o,
    output [17:0]tag_o
);
    wire [17:0] lo, hi;

    DistributedRAM #(
        .DATA_WIDTH(18),
        .ADDR_WIDTH(8)
    ) tag_lo (
        .a(index[7:0]),
        .d(tag_i),
        .clk(clk),
        .we(write & ~index[8]),
        .spo(lo)
    );

    DistributedRAM #(
        .DATA_WIDTH(18),
        .ADDR_WIDTH(8)
    ) tag_hi (
        .a(index[7:0]),
        .d(tag_i),
        .clk(clk),
        .we(write & index[8]),
        .spo(hi)
    );

    (* keep = "true" *) wire eq_lo = (lo == cmp_i);
    (* keep = "true" *) wire eq_hi = (hi == cmp_i);
    assign match_o = index[8] ? eq_hi : eq_lo;
    assign tag_o   = index[8] ? hi : lo;

endmodule

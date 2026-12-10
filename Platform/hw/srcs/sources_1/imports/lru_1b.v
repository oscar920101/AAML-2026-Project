`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:54:52 PM
// Design Name: 
// Module Name: lru_1b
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


// LRU bit per set. The caller supplies the new value and the write index
// (dcache_pro.v writes it one cycle late, see there).
module lru_1b(
    input clk,
    input we,
    input [8:0]windex,
    input lru_i,
    input [8:0]index,
    output lru
);
    DistributedRAM_DP #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(9)
    ) lru_arr (
        .wa(windex),
        .d(lru_i),
        .clk(clk),
        .we(we),
        .ra(index),
        .spo(lru)
    );

endmodule

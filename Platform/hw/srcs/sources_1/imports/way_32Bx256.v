`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:37:30 PM
// Design Name: 
// Module Name: way_32Bx256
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


module way_32Bx256(
    input clk,
	input rst_n,
	input invalidate,
    input write,
    input wr_vld,
    input [18:0]tag_i,
    input [7:0]index,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [255:0]mem_data,
    input vld_i,
    output [18:0]tag_o,
    output [31:0]cpu_inst_o,
    output vld_o
);
    // parameter definition //
    
    // Tag and valid are read through a register, like the data BRAM: all three
    // describe the index of the previous cycle (icache_plus.v's
    // sram_working_idx), which is the only time icache_plus.v uses them
    // (timing, 100 MHz: the index -> tag/valid read -> compare -> FSM path).
    // invalidate clears the registered valid bit together with the array.
    wire [18:0] tag_rd;
    wire        vld_rd;
    reg  [18:0] tag_q;
    reg         vld_q;
    vld_block1bx256 v_arr(.clk(clk), .rst_n(rst_n), .invalidate(invalidate), .write(wr_vld), .vld_i(vld_i), .index(index), .vld_o(vld_rd));
    tag_block19bx256 t_arr (.clk(clk), .write(write), .index(index), .tag_i(tag_i), .tag_o(tag_rd));
    data_block32Bx256 d_arr (.clk(clk), .mem_wr(write), .index(index), .word_ofs(word_offset), .mem_data(mem_data), .cpu_inst_o(cpu_inst_o));

    always @(posedge clk) tag_q <= tag_rd;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) vld_q <= 1'b0;
        else        vld_q <= vld_rd & ~invalidate;
    end
    assign tag_o = tag_q;
    assign vld_o = vld_q;

endmodule
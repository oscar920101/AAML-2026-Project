`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:57:22 PM
// Design Name: 
// Module Name: data_block32B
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


module data_block32B(
    input clk,
    input cpu_wr,
    input mem_wr,
    input [3:0]mask,
    input [8:0]index,
    input [2:0]word_offset, 
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
    output [31:0]cpu_data_o,
    output [255:0]mem_data_o
    );
    
    // parameter definition //
    wire [7:0] word_ena = (1 << word_offset);
    wire [31:0] word_o [0:7];
    reg  [3:0] wea [0:7];
    reg [31:0] data_i[0:7];
    
    // write policy //
    // A store (cpu_wr: a hit in IDLE, or RECOMP after a fill) is written one
    // cycle later from registered copies (timing, 95 MHz: cpu_wr comes from
    // the tag compare and used to drive the BRAM byte enables directly). The
    // copies are taken every cycle without an enable, so the late cpu_wr only
    // reaches the D input of cpu_wr_q.
    //
    // Nothing reads the line in that next cycle except through SDPBRAMD's
    // read-during-write bypass: the next CPU access reaches the cache at least
    // two cycles after a store (MEM.v takes one access at a time), and a line
    // fill / write-back / clean starts in IDLE and reads or writes the data
    // RAM one or more cycles later. So mem_wr (RMEND) never coincides with
    // cpu_wr_q, and mem_wr selects the write data alone.
    reg        cpu_wr_q = 1'b0;
    reg [3:0]  mask_q;
    reg [8:0]  index_q;
    reg [2:0]  word_q;
    reg [31:0] cpu_data_q;
    always @(posedge clk) begin
        cpu_wr_q   <= cpu_wr;
        mask_q     <= mask;
        index_q    <= index;
        word_q     <= word_offset;
        cpu_data_q <= cpu_data_i;
    end
    wire [7:0] word_ena_q = (1 << word_q);
    wire [8:0] waddr = cpu_wr_q ? index_q : index;

    integer i;
    always@(*)begin
        for(i = 0; i < 8 ; i = i + 1)begin
            if(cpu_wr_q)
                wea[i] = word_ena_q[i] ? mask_q : 4'b0000;
            else if(mem_wr)
                wea[i] = 4'hf;
            else
                wea[i] = 4'b0000;
            data_i[i] = mem_wr ? mem_data_i[i*32 + 31 -: 32] : cpu_data_q;
        end
    end

    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            SDPBRAMD #(
                .ADDR_WIDTH(9)
            ) b (
                .clk(clk), 
                .we(wea[j]), 
                .waddr(waddr),
                .din(data_i[j]), 
                .raddr(index), 
                .dout(word_o[j])
            );
        end
    endgenerate
    
    // read policy //
    assign cpu_data_o = word_o[word_offset];
    assign mem_data_o = {word_o[7],word_o[6],word_o[5],word_o[4],word_o[3],word_o[2],word_o[1],word_o[0]};
    
    
endmodule
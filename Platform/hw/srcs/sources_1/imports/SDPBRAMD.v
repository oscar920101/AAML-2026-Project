`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2026/01/06 15:15:13
// Design Name: 
// Module Name: SDPBRAMD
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


module SDPBRAMD #(
    parameter ADDR_WIDTH = 9
)(
    input wire clk,
    input wire [3:0] we,
    input wire [ADDR_WIDTH-1:0] waddr,
    input wire [31:0] din,
    input wire [ADDR_WIDTH-1:0] raddr,
    output reg [31:0] dout
);

    localparam DEPTH = 1 << ADDR_WIDTH;

    (* ram_style = "block" *)
    reg [31:0] ram [0:DEPTH-1];

    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) begin
            ram[i] = 0;
        end
    end

    reg [31:0] ram_dout;
    always @(posedge clk) begin
        if (we[0]) ram[waddr][7:0]   <= din[7:0];
        if (we[1]) ram[waddr][15:8]  <= din[15:8];
        if (we[2]) ram[waddr][23:16] <= din[23:16];
        if (we[3]) ram[waddr][31:24] <= din[31:24];
        
        ram_dout <= ram[raddr]; 
    end

    // Read-during-write bypass: dout shows din for the bytes written in the
    // same cycle as the read of that address. The address match and the
    // write enable are registered separately and ANDed afterwards, so the
    // late write enable (D-cache hit -> store) goes to a flop's D input,
    // not through the compare into its set/reset pin (timing, 90 MHz).
    // extract_reset = "no": otherwise synthesis maps part of the write-enable
    // logic onto the flop's synchronous set pin again.
    reg        bypass_addr_eq;
    (* extract_reset = "no" *) reg [3:0] bypass_we_q;
    reg [31:0] bypass_din;
    wire [3:0] bypass_we = bypass_we_q & {4{bypass_addr_eq}};

    always @(posedge clk) begin
        bypass_addr_eq <= (waddr == raddr);
        bypass_we_q    <= we;
        if (waddr == raddr)
            bypass_din <= din;
    end

    always @(*) begin
        dout[7:0]   = bypass_we[0] ? bypass_din[7:0]   : ram_dout[7:0];
        dout[15:8]  = bypass_we[1] ? bypass_din[15:8]  : ram_dout[15:8];
        dout[23:16] = bypass_we[2] ? bypass_din[23:16] : ram_dout[23:16];
        dout[31:24] = bypass_we[3] ? bypass_din[31:24] : ram_dout[31:24];
    end

endmodule
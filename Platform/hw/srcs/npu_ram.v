`timescale 1ns / 1ps
// =============================================================================
// npu_sdp_ram -- simple dual-port block RAM (1 write port with byte enables,
// 1 read port with registered output, read latency 1).
// =============================================================================
module npu_sdp_ram #(
    parameter DEPTH = 1024,
    parameter AW    = 10
) (
    input             clk,
    input      [ 3:0] we,
    input      [AW-1:0] waddr,
    input      [31:0] wdata,
    input      [AW-1:0] raddr,
    output reg [31:0] rdata
);
    (* ram_style = "block" *) reg [31:0] mem [0:DEPTH-1];
    integer i;
    always @(posedge clk) begin
        for (i = 0; i < 4; i = i + 1)
            if (we[i]) mem[waddr][8*i +: 8] <= wdata[8*i +: 8];
        rdata <= mem[raddr];
    end
endmodule

// =============================================================================
// npu_xbank -- 2560 x 32 word RAM (full-word writes), read latency 1.
// Built as 2048 + 512 words so it maps to 2 RAMB36 + 1 RAMB18 instead of the
// 4 RAMB36 a single 2560-deep array gets.
// =============================================================================
module npu_xbank (
    input             clk,
    input             we,
    input      [11:0] waddr,
    input      [31:0] wdata,
    input      [11:0] raddr,
    output     [31:0] rdata
);
    (* ram_style = "block" *) reg [31:0] lo [0:2047];
    (* ram_style = "block" *) reg [31:0] hi [0:511];
    reg [31:0] lo_q, hi_q;
    reg        sel_hi;
    always @(posedge clk) begin
        if (we && !waddr[11]) lo[waddr[10:0]] <= wdata;
        if (we &&  waddr[11]) hi[waddr[8:0]]  <= wdata;
        lo_q   <= lo[raddr[10:0]];
        hi_q   <= hi[raddr[8:0]];
        sel_hi <= raddr[11];
    end
    assign rdata = sel_hi ? hi_q : lo_q;
endmodule

// =============================================================================
// npu_mac -- one int9 x int9 multiply-accumulate on a DSP48
//   m <= a * b;  if (ce) p <= load ? m : p + m
// (small multipliers are otherwise implemented in LUTs by synthesis)
// =============================================================================
(* use_dsp = "yes" *)
module npu_mac (
    input                    clk,
    input      signed [ 8:0] a,
    input      signed [ 8:0] b,
    input                    ce,
    input                    load,
    output reg signed [31:0] p
);
    reg signed [17:0] m;
    always @(posedge clk) begin
        m <= a * b;
        if (ce) p <= load ? {{14{m[17]}}, m} : p + {{14{m[17]}}, m};
    end
endmodule

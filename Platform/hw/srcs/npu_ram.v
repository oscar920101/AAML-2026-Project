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
// npu_xbank -- GEMM X bank: 32-bit words, full-word writes, read latency 1.
//   region A: words 0..2559, built as 2048 + 512 words (2 RAMB36 + 1 RAMB18
//             instead of the 4 RAMB36 a single 2560-deep array gets)
//   region B: words 3072..4095 (1 RAMB36)
// Words 2560..3071 do not exist (reads give 0, writes are dropped).
// Each RAM's output latch is reset to 0 in a cycle that reads another RAM
// (the block RAM's own synchronous output reset), so the read word is the OR
// of the three: no select register and no wider mux than the old 2 to 1.
// =============================================================================
module npu_xbank (
    input             clk,
    input             we,
    input      [11:0] waddr,
    input      [31:0] wdata,
    input      [11:0] raddr,
    output     [31:0] rdata
);
    (* ram_style = "block" *) reg [31:0] lo  [0:2047];
    (* ram_style = "block" *) reg [31:0] hi  [0:511];
    (* ram_style = "block" *) reg [31:0] rb  [0:1023];
    reg [31:0] lo_q, hi_q, rb_q;
    always @(posedge clk) begin
        if (we && !waddr[11])            lo[waddr[10:0]] <= wdata;
        if (we && waddr[11:9] == 3'b100) hi[waddr[8:0]]  <= wdata;
        if (we && waddr[11:10] == 2'b11) rb[waddr[9:0]]  <= wdata;
    end
    always @(posedge clk)
        if (raddr[11]) lo_q <= 32'd0; else lo_q <= lo[raddr[10:0]];
    always @(posedge clk)
        if (raddr[11:9] != 3'b100) hi_q <= 32'd0; else hi_q <= hi[raddr[8:0]];
    always @(posedge clk)
        if (raddr[11:10] != 2'b11) rb_q <= 32'd0; else rb_q <= rb[raddr[9:0]];
    assign rdata = lo_q | hi_q | rb_q;
endmodule

// =============================================================================
// npu_mac2 -- multiply-accumulate on one DSP48 with its pre-adder:
//   ad <= hi * 2^16 + lo;  m <= ad * x;  if (ce) p <= load ? m : p + m
// With hi = 0 it is a plain int9 x int9 MAC. With two int8 weights hi, lo it
// accumulates two channels at once: p = HI * 2^16 + LO, where
// HI = sum hi*x and LO = sum lo*x (npu_gemm.v separates them).
// Latency: inputs at t0, p updated at the end of t2 (ce/load sampled at t2).
// A DSP48E1 instance, because synthesis does not infer the pre-adder from
// behavioral code here (it put the add in a second DSP). Registers used:
// AD (pre-adder out), B, M, P; A and D come straight from fabric registers.
// Simulation needs the unisims library (tools/hw_sim/run.sh).
// =============================================================================
module npu_mac2 (
    input                clk,
    input  signed [ 8:0] x,
    input  signed [ 7:0] hi,
    input  signed [ 8:0] lo,
    input                ce,
    input                load,
    output signed [43:0] p
);
    wire [47:0] p48;
    assign p = p48[43:0];
    DSP48E1 #(
        .A_INPUT("DIRECT"), .B_INPUT("DIRECT"),
        .USE_DPORT("TRUE"), .USE_MULT("MULTIPLY"), .USE_SIMD("ONE48"),
        .AUTORESET_PATDET("NO_RESET"), .MASK(48'h3FFFFFFFFFFF), .PATTERN(48'h0),
        .SEL_MASK("MASK"), .SEL_PATTERN("PATTERN"), .USE_PATTERN_DETECT("NO_PATDET"),
        .ACASCREG(0), .AREG(0), .ADREG(1), .ALUMODEREG(0), .BCASCREG(1), .BREG(1),
        .CARRYINREG(0), .CARRYINSELREG(0), .CREG(0), .DREG(0), .INMODEREG(0),
        .MREG(1), .OPMODEREG(0), .PREG(1)
    ) u_dsp (
        .CLK(clk),
        // A = hi * 2^16 (25 bits, sign-extended to 30), D = lo; INMODE: AD = D + A, B2
        .A({{5{hi[7]}}, hi, 16'd0}), .D({{16{lo[8]}}, lo}), .B({{9{x[8]}}, x}),
        .C(48'd0), .CARRYIN(1'b0),
        .INMODE(5'b00100), .ALUMODE(4'b0000), .CARRYINSEL(3'b000),
        // P = M (load) or P + M; X = M, Y = M, Z = 0 / P
        .OPMODE(load ? 7'b0000101 : 7'b0100101),
        .CEA1(1'b0), .CEA2(1'b0), .CEB1(1'b0), .CEB2(1'b1), .CEC(1'b0), .CED(1'b0),
        .CEAD(1'b1), .CEM(1'b1), .CEP(ce),
        .CEALUMODE(1'b0), .CECARRYIN(1'b0), .CECTRL(1'b0), .CEINMODE(1'b0),
        .RSTA(1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0), .RSTM(1'b0), .RSTP(1'b0),
        .RSTALLCARRYIN(1'b0), .RSTALUMODE(1'b0), .RSTCTRL(1'b0), .RSTINMODE(1'b0),
        .ACIN(30'd0), .BCIN(18'd0), .PCIN(48'd0), .CARRYCASCIN(1'b0), .MULTSIGNIN(1'b0),
        .P(p48),
        .ACOUT(), .BCOUT(), .PCOUT(), .CARRYCASCOUT(), .MULTSIGNOUT(), .CARRYOUT(),
        .OVERFLOW(), .UNDERFLOW(), .PATTERNDETECT(), .PATTERNBDETECT()
    );
endmodule

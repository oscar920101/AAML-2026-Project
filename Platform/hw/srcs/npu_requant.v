`timescale 1ns / 1ps
// =============================================================================
// npu_requant.v -- one TFLM-exact int32 -> int8 requantization lane
//
//   v   = acc + bias                                   (int32, wraps)
//   y   = MultiplyByQuantizedMultiplier(v, mult, shift)
//         = RDBPOT(SRDHM(v << ls, mult), rs)   ls = max(shift,0), rs = max(-shift,0)
//   out = clamp(y + zp, act_min, act_max)
//
// Fully pipelined: one value per cycle, fixed latency LAT cycles from in_valid
// to out_valid. 'in_tag' travels with the value.
// =============================================================================
module npu_requant #(
    parameter TAGW = 4
) (
    input                 clk,
    input                 in_valid,
    input      [31:0]     in_acc,
    input      [31:0]     in_bias,
    input      [TAGW-1:0] in_tag,
    // static parameters (stable while the op runs)
    input      [31:0]     mult,
    input      [ 5:0]     lshift,    // 0..31
    input      [ 5:0]     rshift,    // 0..31
    input      [31:0]     zp,
    input      [31:0]     act_min,
    input      [31:0]     act_max,
    output reg            out_valid,
    output reg [ 7:0]     out_q,
    output reg [TAGW-1:0] out_tag
);
    localparam LAT = 9;

    // valid / tag pipeline
    reg [LAT-2:0]  vp;
    reg [TAGW-1:0] tp [0:LAT-2];
    integer i;
    always @(posedge clk) begin
        vp[0] <= in_valid;
        tp[0] <= in_tag;
        for (i = 1; i < LAT-1; i = i + 1) begin
            vp[i] <= vp[i-1];
            tp[i] <= tp[i-1];
        end
        out_valid <= vp[LAT-2];
        out_tag   <= tp[LAT-2];
    end

    // s1: add bias
    reg [31:0] s1_v;
    always @(posedge clk) s1_v <= in_acc + in_bias;

    // s2: left shift
    reg signed [31:0] s2_v;
    always @(posedge clk) s2_v <= s1_v << lshift;

    // s3..s5: 32x32 signed multiply (pipelined so it maps onto DSP48 cascades)
    reg signed [31:0] s3_a, s3_b;
    reg signed [63:0] s4_p, s5_p;
    reg               s3_ovf, s4_ovf, s5_ovf;
    always @(posedge clk) begin
        s3_a   <= s2_v;
        s3_b   <= mult;
        s3_ovf <= (s2_v == 32'sh80000000) && (mult == 32'h80000000);
        s4_p   <= s3_a * s3_b;
        s4_ovf <= s3_ovf;
        s5_p   <= s4_p;
        s5_ovf <= s4_ovf;
    end

    // s6: SRDHM = (p + nudge) / 2^31, truncating toward zero
    reg signed [63:0] s6_n;
    reg               s6_ovf;
    always @(posedge clk) begin
        s6_n   <= s5_p + (s5_p[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
        s6_ovf <= s5_ovf;
    end
    // truncating division by 2^31: floor for >= 0, add (2^31-1) first for < 0
    wire signed [63:0] s6_adj = s6_n + (s6_n[63] ? 64'sh7FFFFFFF : 64'sd0);
    wire signed [31:0] srdhm  = s6_ovf ? 32'sh7FFFFFFF : s6_adj[62:31];

    // s7: RDBPOT (rounding divide by power of two)
    reg signed [31:0] s7_q;
    reg        [31:0] s7_rem, s7_thr;
    always @(posedge clk) begin
        s7_q   <= srdhm >>> rshift;
        s7_rem <= srdhm & ((32'd1 << rshift) - 32'd1);
        s7_thr <= (((32'd1 << rshift) - 32'd1) >> 1) + (srdhm[31] ? 32'd1 : 32'd0);
    end

    // s8: round + zero point
    reg signed [31:0] s8_y;
    always @(posedge clk)
        s8_y <= s7_q + ((s7_rem > s7_thr) ? 32'sd1 : 32'sd0) + $signed(zp);

    // s9: clamp
    always @(posedge clk) begin
        if (s8_y < $signed(act_min))      out_q <= act_min[7:0];
        else if (s8_y > $signed(act_max)) out_q <= act_max[7:0];
        else                              out_q <= s8_y[7:0];
    end
endmodule

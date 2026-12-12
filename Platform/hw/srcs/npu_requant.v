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

// =============================================================================
// npu_requant2 -- npu_requant with two parameter sets, chosen per value by
// in_sel (0: mult/lshift/..., 1: mult2/lshift2/...). Same latency and
// arithmetic; the select travels with the value and picks each stage's
// parameter one register ahead of its use. Used by EWISE's fused LayerNorm
// mode (ADD values with set 0, SQUARED_DIFFERENCE values with set 1).
// =============================================================================
module npu_requant2 #(
    parameter TAGW = 4
) (
    input                 clk,
    input                 in_valid,
    input                 in_sel,
    input      [31:0]     in_acc,
    input      [TAGW-1:0] in_tag,
    input      [31:0]     mult,   mult2,
    input      [ 5:0]     lshift, lshift2,
    input      [ 5:0]     rshift, rshift2,
    input      [31:0]     zp,     zp2,
    input      [31:0]     act_min, act_min2,
    input      [31:0]     act_max, act_max2,
    output reg            out_valid,
    output reg [ 7:0]     out_q,
    output reg [TAGW-1:0] out_tag
);
    localparam LAT = 9;

    reg [LAT-2:0]  vp;
    reg [TAGW-1:0] tp [0:LAT-2];
    reg [LAT-2:0]  sp;               // in_sel per stage (sp[i] = stage i+1)
    integer i;
    always @(posedge clk) begin
        vp[0] <= in_valid;
        tp[0] <= in_tag;
        sp[0] <= in_sel;
        for (i = 1; i < LAT-1; i = i + 1) begin
            vp[i] <= vp[i-1];
            tp[i] <= tp[i-1];
            sp[i] <= sp[i-1];
        end
        out_valid <= vp[LAT-2];
        out_tag   <= tp[LAT-2];
    end

    // s1: value and its left shift amount
    reg [31:0] s1_v;
    reg [ 5:0] s1_ls;
    always @(posedge clk) begin
        s1_v  <= in_acc;
        s1_ls <= in_sel ? lshift2 : lshift;
    end

    // s2: left shift
    reg signed [31:0] s2_v;
    always @(posedge clk) s2_v <= s1_v << s1_ls;

    // s3..s5: 32x32 signed multiply
    reg signed [31:0] s3_a, s3_b;
    reg signed [63:0] s4_p, s5_p;
    reg               s3_ovf, s4_ovf, s5_ovf;
    wire       [31:0] m_s2 = sp[1] ? mult2 : mult;   // value is in s2
    always @(posedge clk) begin
        s3_a   <= s2_v;
        s3_b   <= m_s2;
        s3_ovf <= (s2_v == 32'sh80000000) && (m_s2 == 32'h80000000);
        s4_p   <= s3_a * s3_b;
        s4_ovf <= s3_ovf;
        s5_p   <= s4_p;
        s5_ovf <= s4_ovf;
    end

    // s6: SRDHM; the right shift amount for s7 is picked here
    reg signed [63:0] s6_n;
    reg               s6_ovf;
    reg        [ 5:0] s6_rs;
    always @(posedge clk) begin
        s6_n   <= s5_p + (s5_p[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
        s6_ovf <= s5_ovf;
        s6_rs  <= sp[4] ? rshift2 : rshift;          // value is in s5
    end
    wire signed [63:0] s6_adj = s6_n + (s6_n[63] ? 64'sh7FFFFFFF : 64'sd0);
    wire signed [31:0] srdhm  = s6_ovf ? 32'sh7FFFFFFF : s6_adj[62:31];

    // s7: RDBPOT; zero point for s8 picked here
    reg signed [31:0] s7_q;
    reg        [31:0] s7_rem, s7_thr, s7_zp;
    always @(posedge clk) begin
        s7_q   <= srdhm >>> s6_rs;
        s7_rem <= srdhm & ((32'd1 << s6_rs) - 32'd1);
        s7_thr <= (((32'd1 << s6_rs) - 32'd1) >> 1) + (srdhm[31] ? 32'd1 : 32'd0);
        s7_zp  <= sp[5] ? zp2 : zp;                  // value is in s6
    end

    // s8: round + zero point; clamp bounds for s9 picked here
    reg signed [31:0] s8_y;
    reg        [31:0] s8_lo, s8_hi;
    always @(posedge clk) begin
        s8_y  <= s7_q + ((s7_rem > s7_thr) ? 32'sd1 : 32'sd0) + $signed(s7_zp);
        s8_lo <= sp[6] ? act_min2 : act_min;         // value is in s7
        s8_hi <= sp[6] ? act_max2 : act_max;
    end

    // s9: clamp
    always @(posedge clk) begin
        if (s8_y < $signed(s8_lo))      out_q <= s8_lo[7:0];
        else if (s8_y > $signed(s8_hi)) out_q <= s8_hi[7:0];
        else                            out_q <= s8_y[7:0];
    end
endmodule

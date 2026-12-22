// Iterative radix-2 restoring divider for DIV / DIVU / REM / REMU.
//
// Same interface and handshake as SRTDivider, which it replaces: start_i is a
// one-cycle pulse with the operands, DIV_done is a one-cycle pulse and DIV_out
// is valid in that cycle. SRTDivider is fully pipelined (41 stages of state,
// about 4.4K LUTs and 4.8K FFs), but EX holds the divide until DIV_done, so
// there is never more than one in flight. This one keeps a single copy of the
// state and takes 36 cycles.
//
// RISC-V special cases come out of the loop by themselves:
//   x / 0        every trial subtraction of 0 succeeds: |q| = 2^32 - 1, r = |x|.
//                The quotient is not negated then, so q = -1 and r = x.
//   -2^31 / -1   |q| = 2^31, signs equal, not negated: q = -2^31, r = 0.
module IterDivider (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start_i,
    input  wire [31:0] remainder_i,    // dividend
    input  wire [31:0] divisor_i,
    input  wire [ 2:0] MUL_DIV_ctrl_i, // [0] unsigned, [1] remainder

    output wire [31:0] DIV_out,
    output wire        DIV_done
);
    // Input registers (timing: the operands come from EX's forwarding muxes)
    reg [31:0] a_in, d_in;
    reg [ 1:0] op;                     // {remainder, unsigned}
    reg        s_load;
    always @(posedge clk) begin
        if (start_i) begin
            a_in <= remainder_i;
            d_in <= divisor_i;
            op   <= MUL_DIV_ctrl_i[1:0];
        end
    end
    wire a_neg = a_in[31] & ~op[0];
    wire d_neg = d_in[31] & ~op[0];

    // One quotient bit per cycle: q holds the dividend bits still to be used
    // (top) and the quotient bits found so far (bottom).
    reg  [31:0] r, q, d;
    reg  [ 4:0] cnt;
    reg         run, s_fix, s_done;
    wire [32:0] r_sh = {r, q[31]};
    wire [33:0] diff = {1'b0, r_sh} - {2'b00, d};
    wire        ge   = ~diff[33];      // r_sh >= d

    // Sign fix-up of the selected result
    wire        neg   = op[1] ? a_neg : ((a_neg ^ d_neg) & (|d));
    wire [31:0] mag   = op[1] ? r : q;
    reg  [31:0] mag_q;
    reg         neg_q;
    reg  [31:0] out;

    always @(posedge clk) begin
        if (s_load) begin
            r   <= 32'd0;
            q   <= (a_in ^ {32{a_neg}}) + {31'd0, a_neg};
            d   <= (d_in ^ {32{d_neg}}) + {31'd0, d_neg};
            cnt <= 5'd31;
        end else if (run) begin
            r   <= ge ? diff[31:0] : r_sh[31:0];
            q   <= {q[30:0], ge};
            cnt <= cnt - 5'd1;
        end
        mag_q <= mag;
        neg_q <= neg;
        out   <= (mag_q ^ {32{neg_q}}) + {31'd0, neg_q};
    end

    reg s_out;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_load <= 1'b0; run <= 1'b0; s_fix <= 1'b0; s_out <= 1'b0; s_done <= 1'b0;
        end else begin
            s_load <= start_i;
            run    <= s_load | (run & (cnt != 5'd0));
            s_fix  <= run & (cnt == 5'd0) & ~s_load;   // r, q final next cycle
            s_out  <= s_fix;
            s_done <= s_out;
        end
    end
    assign DIV_out  = out;
    assign DIV_done = s_done;
endmodule

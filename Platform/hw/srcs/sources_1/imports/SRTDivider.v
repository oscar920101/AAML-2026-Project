module SRTDivider (
    input clk,
    input rst_n,
    input start_i,
    input wire [31:0] remainder_i,
    input wire [31:0] divisor_i,

    input wire [2:0] MUL_DIV_ctrl_i,

    output wire [31:0] DIV_out,
    output wire DIV_done
);

    // Input stage (timing, 100 MHz): operands and control are registered
    // before the absolute value and normalization, which used to follow EX's
    // forwarding mux in the same cycle. One more cycle per divide; like the
    // other stages it is clocked every cycle and start walks along with it.
    reg  [31:0] remainder, divisor;
    reg  [2:0]  MUL_DIV_ctrl;
    reg         start;
    always @(posedge clk) begin
        remainder    <= remainder_i;
        divisor      <= divisor_i;
        MUL_DIV_ctrl <= MUL_DIV_ctrl_i;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) start <= 1'b0;
        else        start <= start_i;
    end

    // start
    wire unsign;
    wire rem;
    assign unsign = MUL_DIV_ctrl[0];
    assign rem = MUL_DIV_ctrl[1];

    wire remainder_sign;
    wire divisor_sign;
    assign remainder_sign = remainder[31];
    assign divisor_sign = divisor[31];

    wire [31:0] abs_remainder;
    wire [31:0] abs_divisor;
    assign abs_remainder = remainder_sign & (~unsign) ? -remainder : remainder;
    assign abs_divisor = divisor_sign & (~unsign) ? -divisor : divisor;

    // for normalize
    wire [65:0] r_o [3:0];
    wire [33:0] d_o [3:0];
    wire [4:0] shift_o [3:0];

    // processing
    wire [65:0] r_1 [15:0]; // sign + 65 bits 
    wire [65:0] r_2 [15:0];

    wire [31:0] pos_q [15:0];
    wire [31:0] neg_q [15:0];

    // end
    wire [31:0] quotient;
    wire [31:0] remain;

    wire [31:0] q;
    wire [65:0] r;

    // Pipeline-register outputs are declared before the restoration logic
    // that reads their final stages.  Some tools reject implicit forward nets.
    wire r_start_o[20:0];
    wire [31:0] r_r_o [20:0];
    wire [33:0] r_d_o [20:0];
    wire [33:0] r_neg_d_o [20:0];
    wire [65:0] r_r_1_o [20:0];
    wire [65:0] r_r_2_o [20:0];
    wire [31:0] r_pos_q_o [20:0];
    wire [31:0] r_neg_q_o [20:0];
    wire [4:0] r_shift_o [20:0];
    wire r_r_sign_o [20:0];
    wire r_d_sign_o [20:0];
    wire r_unsign_o [20:0];
    wire r_rem_o [20:0];

    // Stage-select register outputs (see m_QuotientSelects), indexed by g_i
    wire        ms_start_a [18:3];
    wire [31:0] ms_r_a     [18:3];
    wire [33:0] ms_d_a     [18:3];
    wire [33:0] ms_nd_a    [18:3];
    wire [4:0]  ms_shift_a [18:3];
    wire        ms_rs_a    [18:3];
    wire        ms_ds_a    [18:3];
    wire        ms_un_a    [18:3];
    wire        ms_rem_a   [18:3];

    assign q = r_pos_q_o[19] - r_neg_q_o[19]; // for restoration (18)
    assign r = r_r_1_o[19] + r_r_2_o[19]; // for restoration (18)

    wire [31:0] q_out; // final process (19)
    wire [33:0] r_out; // final process (19)
    wire d_zero;
    wire d_one;

    // Stage 21 (timing, 105 MHz: q_out / r_out and the sign fix-up did not
    // fit in one cycle): q_out, the shifted remainder and the flags are
    // registered first; DIV_done comes one cycle later (Exec waits for it).
    reg [31:0] s_q, s_r_in;
    reg [33:0] s_r;
    reg        s_dzero, s_done_pre, s_none, s_rsgn, s_dsgn, s_uns, s_rem;
    always @(posedge clk) begin
        s_q     <= r_pos_q_o[20] - r_neg_q_o[20];
        s_r     <= (r_r_1_o[20][65:32] + r_r_2_o[20][65:32]) >>> r_shift_o[20];
        s_r_in  <= r_r_o[20];
        s_dzero <= ~(|r_d_o[20]);
        s_none  <= (r_shift_o[20] == 5'd31); // |divisor| == 1: initial r ~ d breaks SRT bound r <= 2/3 d, bypass
        s_rsgn  <= r_r_sign_o[20];
        s_dsgn  <= r_d_sign_o[20];
        s_uns   <= r_unsign_o[20];
        s_rem   <= r_rem_o[20];
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) s_done_pre <= 1'b0;
        else        s_done_pre <= r_start_o[20];
    end
    assign q_out = s_q;
    assign r_out = s_r;
    assign d_zero = s_dzero;
    assign d_one = s_none;

    assign quotient = d_zero ? -1 :
                      d_one  ? (s_dsgn & (~s_uns) ? -s_r_in : s_r_in) :
                      (s_rsgn ^ s_dsgn) & (~s_uns) ? -q_out : q_out; // divide by 0: q = -1
    assign remain = d_zero ? s_r_in : d_one ? 32'b0 : s_rsgn & (~s_uns) ? -r_out[31:0] : r_out[31:0]; // divide by 0: r = r_input

    // Output stage (timing): the sign fix-up, remainder shift and
    // quotient/remainder select are registered, so DIV_out comes straight from
    // flip-flops instead of feeding EX's result mux through ~20 logic levels.
    // Latency is one cycle longer; DIV_out is still valid on the DIV_done cycle.
    reg [31:0] div_out_r;
    reg        div_done_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            div_out_r  <= 32'b0;
            div_done_r <= 1'b0;
        end else begin
            div_out_r  <= s_rem ? remain : quotient;
            div_done_r <= s_done_pre;
        end
    end
    assign DIV_out  = div_out_r;
    assign DIV_done = div_done_r;

    // stage EX0
    DivideLeftShift m_DivideLeftShift(
        .r_i({{34'b0}, abs_remainder}),
        .d_i({{ 2'b0}, abs_divisor}),
        .shift_i(5'b0),
        .r_o(r_o[0]),
        .d_o(d_o[0]),
        .shift_o(shift_o[0])
    );

    DIV_Reg m_DIV_0_Reg(
        .clk(clk),
        .rst_n(rst_n),
        .start_i(start),
        .r_i(remainder),
        .d_i(d_o[0]),
        .neg_d_i(-d_o[0]),
        .r_1_i(r_o[0]),
        .r_2_i(66'b0),
        .pos_q_i(32'b0),
        .neg_q_i(32'b0),
        .shift_i(shift_o[0]),
        .r_sign_i(remainder_sign),
        .d_sign_i(divisor_sign),
        .unsign_i(unsign),
        .rem_i(rem),

        .start_o(r_start_o[0]),
        .r_o(r_r_o[0]),
        .d_o(r_d_o[0]),
        .neg_d_o(r_neg_d_o[0]),
        .r_1_o(r_r_1_o[0]),
        .r_2_o(r_r_2_o[0]),
        .pos_q_o(r_pos_q_o[0]),
        .neg_q_o(r_neg_q_o[0]),
        .shift_o(r_shift_o[0]),
        .r_sign_o(r_r_sign_o[0]),
        .d_sign_o(r_d_sign_o[0]),
        .unsign_o(r_unsign_o[0]),
        .rem_o(r_rem_o[0])
    );

    genvar g_i;
    generate
        for (g_i = 0; g_i < 3; g_i = g_i + 1) begin: m_DIV_Shifters
            DivideLeftShift m_DivideLeftShift(
                .r_i(r_r_1_o[g_i]),
                .d_i(r_d_o[g_i]),
                .shift_i(r_shift_o[g_i]),
                .r_o(r_o[g_i + 1]),
                .d_o(d_o[g_i + 1]),
                .shift_o(shift_o[g_i + 1])
            );
        end

        for (g_i = 0; g_i < 3; g_i = g_i + 1) begin: m_DIV_Shifting_Regs
            DIV_Reg m_DIV_Reg(
                .clk(clk),
                .rst_n(rst_n),
                .start_i(r_start_o[g_i]),
                .r_i(r_r_o[g_i]),
                .d_i(d_o[g_i + 1]),
                .neg_d_i(-d_o[g_i + 1]),
                .r_1_i(r_o[g_i + 1]),
                .r_2_i(66'b0),
                .pos_q_i(32'b0),
                .neg_q_i(32'b0),
                .shift_i(shift_o[g_i + 1]),
                .r_sign_i(r_r_sign_o[g_i]),
                .d_sign_i(r_d_sign_o[g_i]),
                .unsign_i(r_unsign_o[g_i]),
                .rem_i(r_rem_o[g_i]),

                .start_o(r_start_o[g_i + 1]),
                .r_o(r_r_o[g_i + 1]),
                .d_o(r_d_o[g_i + 1]),
                .neg_d_o(r_neg_d_o[g_i + 1]),
                .r_1_o(r_r_1_o[g_i + 1]),
                .r_2_o(r_r_2_o[g_i + 1]),
                .pos_q_o(r_pos_q_o[g_i + 1]),
                .neg_q_o(r_neg_q_o[g_i + 1]),
                .shift_o(r_shift_o[g_i + 1]),
                .r_sign_o(r_r_sign_o[g_i + 1]),
                .d_sign_o(r_d_sign_o[g_i + 1]),
                .unsign_o(r_unsign_o[g_i + 1]),
                .rem_o(r_rem_o[g_i + 1])
            );
        end
    endgenerate

    generate
        // Timing (105 MHz): each radix-4 step takes two cycles. QSel picks the
        // digit, the m_DIV_Sel_Regs stage registers it with the stage state,
        // QApply forms the next partial remainder. 16 more cycles per divide;
        // Exec waits for DIV_done, so only the latency changes.
        for (g_i = 3; g_i < 19; g_i = g_i + 1) begin: m_QuotientSelects
            wire [2:0] q_w;
            wire [5:0] pre6_w;
            reg  [2:0] q_r;
            reg  [5:0] pre6_r;
            wire [31:0] ms_pq, ms_nq;
            wire [65:0] ms_r1, ms_r2;
            QSel m_QSel(
                .r_1_i(r_r_1_o[g_i]), .r_2_i(r_r_2_o[g_i]), .d(r_d_o[g_i]),
                .q_o(q_w), .pre6_o(pre6_w)
            );
            always @(posedge clk) begin
                q_r    <= q_w;
                pre6_r <= pre6_w;
            end
            DIV_Reg m_DIV_Sel_Reg(
                .clk(clk), .rst_n(rst_n),
                .start_i(r_start_o[g_i]), .r_i(r_r_o[g_i]), .d_i(r_d_o[g_i]), .neg_d_i(r_neg_d_o[g_i]),
                .r_1_i(r_r_1_o[g_i]), .r_2_i(r_r_2_o[g_i]), .pos_q_i(r_pos_q_o[g_i]), .neg_q_i(r_neg_q_o[g_i]),
                .shift_i(r_shift_o[g_i]), .r_sign_i(r_r_sign_o[g_i]), .d_sign_i(r_d_sign_o[g_i]),
                .unsign_i(r_unsign_o[g_i]), .rem_i(r_rem_o[g_i]),
                .start_o(ms_start_a[g_i]), .r_o(ms_r_a[g_i]), .d_o(ms_d_a[g_i]), .neg_d_o(ms_nd_a[g_i]),
                .r_1_o(ms_r1), .r_2_o(ms_r2), .pos_q_o(ms_pq), .neg_q_o(ms_nq),
                .shift_o(ms_shift_a[g_i]), .r_sign_o(ms_rs_a[g_i]), .d_sign_o(ms_ds_a[g_i]),
                .unsign_o(ms_un_a[g_i]), .rem_o(ms_rem_a[g_i])
            );
            QApply m_QApply(
                .r_1_i(ms_r1), .r_2_i(ms_r2), .d(ms_d_a[g_i]), .neg_d(ms_nd_a[g_i]),
                .pos_q(ms_pq), .neg_q(ms_nq), .q(q_r), .pre6(pre6_r),
                .r_1_o(r_1[g_i - 3]), .r_2_o(r_2[g_i - 3]),
                .pos_q_o(pos_q[g_i - 3]), .neg_q_o(neg_q[g_i - 3])
            );
        end

        for (g_i = 3; g_i < 19; g_i = g_i + 1) begin: m_DIV_Processing_Regs // last iteration output: r_*[19]
            DIV_Reg m_DIV_Reg(
                .clk(clk),
                .rst_n(rst_n),
                .start_i(ms_start_a[g_i]),
                .r_i(ms_r_a[g_i]),
                .d_i(ms_d_a[g_i]),
                .neg_d_i(ms_nd_a[g_i]),
                .r_1_i(r_1[g_i - 3]), // last QS
                .r_2_i(r_2[g_i - 3]), // last QS
                .pos_q_i(pos_q[g_i - 3]), // last QS
                .neg_q_i(neg_q[g_i - 3]), // last QS
                .shift_i(ms_shift_a[g_i]),
                .r_sign_i(ms_rs_a[g_i]),
                .d_sign_i(ms_ds_a[g_i]),
                .unsign_i(ms_un_a[g_i]),
                .rem_i(ms_rem_a[g_i]),

                .start_o(r_start_o[g_i + 1]),
                .r_o(r_r_o[g_i + 1]),
                .d_o(r_d_o[g_i + 1]),
                .neg_d_o(r_neg_d_o[g_i + 1]),
                .r_1_o(r_r_1_o[g_i + 1]),
                .r_2_o(r_r_2_o[g_i + 1]),
                .pos_q_o(r_pos_q_o[g_i + 1]),
                .neg_q_o(r_neg_q_o[g_i + 1]),
                .shift_o(r_shift_o[g_i + 1]),
                .r_sign_o(r_r_sign_o[g_i + 1]),
                .d_sign_o(r_d_sign_o[g_i + 1]),
                .unsign_o(r_unsign_o[g_i + 1]),
                .rem_o(r_rem_o[g_i + 1])
            );
        end
    endgenerate

    DIV_Reg m_DIV_20_Reg(
        .clk(clk),
        .rst_n(rst_n),
        .start_i(r_start_o[19]),
        .r_i(r_r_o[19]),
        .d_i(r_d_o[19]),
        .neg_d_i(r_neg_d_o[19]),
        .r_1_i(r), // remainder 1&2 is added to know if the r is pos or neg 
        .r_2_i(r[65] ? {r_d_o[19], 32'b0} : 0), // if r is neg, restore 1 divisor
        .pos_q_i(r_pos_q_o[19]),
        .neg_q_i(r[65] ? {r_neg_q_o[19][31:2], |(r_neg_q_o[19][1:0]), ~r_neg_q_o[19][0]} : r_neg_q_o[19]), // if r is neg, restore quotient by adding -1
        .shift_i(r_shift_o[19]),
        .r_sign_i(r_r_sign_o[19]),
        .d_sign_i(r_d_sign_o[19]),
        .unsign_i(r_unsign_o[19]),
        .rem_i(r_rem_o[19]),

        .start_o(r_start_o[20]),
        .r_o(r_r_o[20]),
        .d_o(r_d_o[20]),
        .neg_d_o(r_neg_d_o[20]),
        .r_1_o(r_r_1_o[20]),
        .r_2_o(r_r_2_o[20]),
        .pos_q_o(r_pos_q_o[20]),
        .neg_q_o(r_neg_q_o[20]),
        .shift_o(r_shift_o[20]),
        .r_sign_o(r_r_sign_o[20]),
        .d_sign_o(r_d_sign_o[20]),
        .unsign_o(r_unsign_o[20]),
        .rem_o(r_rem_o[20])
    );

endmodule

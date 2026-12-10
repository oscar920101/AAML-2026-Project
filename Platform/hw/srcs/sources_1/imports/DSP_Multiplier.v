module DSP_Multiplier (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [31:0] multiplicand,
    input  wire [31:0] multiplier,
    input  wire [ 2:0] MUL_DIV_ctrl,

    output      [31:0] MUL_out,
    output reg         MUL_done
);

    localparam MUL    = 3'b000;
    localparam MULH   = 3'b001;
    localparam MULHSU = 3'b010;
    localparam MULHU  = 3'b011;

    // One 33x33 signed multiply covers all four variants: the operand that is
    // unsigned for this opcode gets a zero top bit, the rest get their sign
    // bit. MULHSU is signed(rs1) x unsigned(rs2), so only the multiplier side
    // is zero-extended there.
    //
    // The previous version sign-extended both operands to 64 bits inside a
    // four-way case, i.e. four independent 64x64 multiplies for the synthesiser
    // to build and mux -- 10 DSP48 slices for what needs at most four.
    wire unsigned_a = (MUL_DIV_ctrl == MULHU);
    wire unsigned_b = (MUL_DIV_ctrl == MULHU) || (MUL_DIV_ctrl == MULHSU);

    wire signed [32:0] a = {unsigned_a ? 1'b0 : multiplicand[31], multiplicand};
    wire signed [32:0] b = {unsigned_b ? 1'b0 : multiplier[31],   multiplier};

    // Two stages (timing, 95 MHz): the operands are registered on start
    // (a_r / b_r, the DSP48 A/B input registers), the product one cycle later
    // (dsp_p, the P register), and MUL_done is high the cycle after that.
    // Before, the forwarding muxes fed the DSP cascade directly. EX holds a
    // multiply until MUL_done (Exec.v), so this only adds one cycle per
    // multiply; the result and when it is read relative to MUL_done are
    // unchanged. The data registers have no reset so they fit in the DSP48.
    reg signed [32:0] a_r, b_r;
    (* use_dsp = "yes" *) reg signed [65:0] dsp_p;
    reg high;
    reg stage1;  // a_r / b_r hold a new operand pair

    always @(posedge clk) begin
        if (start) begin
            a_r <= a;
            b_r <= b;
        end
        if (stage1)
            dsp_p <= a_r * b_r;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            high     <= 1'b0;
            stage1   <= 1'b0;
            MUL_done <= 1'b0;
        end else begin
            if (start) high <= (MUL_DIV_ctrl != MUL);
            stage1   <= start;
            MUL_done <= stage1;
        end
    end

    // Stays readable until the next start, which Backend_top.v's admission
    // check cannot let happen while this result is still in the MEM slot.
    assign MUL_out = high ? dsp_p[63:32] : dsp_p[31:0];

endmodule

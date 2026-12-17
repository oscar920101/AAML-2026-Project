`include "riscv_defs.v"
// Return Address Stack -- predicts jalr-return targets at ID so front-end
// fetch can redirect a cycle earlier than waiting for EX to resolve the real
// target, instead of unconditionally flushing on every jal/jalr like today.
//
// Call/return classification follows the RISC-V hint table (unprivileged
// ISA manual): push on any jal/jalr whose rd is a link register (x1/x5) --
// covers direct calls (jal) and indirect/far calls (jalr rd=link, e.g. the
// `call` pseudo-op's rd=x1,rs1=x1 far-call jalr); predict-pop on jalr whose
// rs1 is a link register AND rd is NOT a link register -- covers `ret`
// (jalr x0,x1,0). is_call and is_return are mutually exclusive by
// construction (is_call requires rd_is_link, is_return requires
// ~rd_is_link), so the "rd=link AND rs1=link" far-call case falls cleanly
// into is_call only, never mistaken for a return.
//
// The stack moves on the cycle ID's instruction is captured into EX: en is
// Exec.v's EX_en, and hold is the admission block (PipelineCtrl.v's
// admit_block_o), which also makes EX_clear capture a bubble instead.
//
// The other EX_clear term, an EX redirect (redirect_flush), is not looked at
// here (timing, 100 MHz: branch compare -> stack pointer did not fit). On that
// cycle ID holds a wrong-path instruction that may still push or pop. undo
// comes one cycle later (Backend_top.v's ex_redirect_q) and puts sp back to its
// value before that cycle. A wrong-path push only wrote stack[sp], which is
// above the restored top, so the entries are already right. ID may hold
// another wrong-path instruction on the undo cycle (PipelineCtrl.v); undo
// keeps it from moving sp or writing an entry.
//
// A prediction is only a hint: EX checks every jalr target and redirects if it
// was wrong (Backend_top.v), so the stack never affects correctness.
module RAS #(
    parameter DEPTH = 8
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire        hold,
    input  wire        undo,
    input  wire        id_load,   // ID takes new content this cycle (ID_en)

    input  wire        id_valid,
    input  wire [31:0] id_inst,
    input  wire [4:0]  id_rd,
    input  wire [4:0]  id_rs1,
    input  wire [31:0] id_pc_p4,

    output wire        predict_valid_o,
    output wire        predicted_o,
    output wire [31:0] predict_pc_o
);

localparam PTR_W = $clog2(DEPTH + 1);

reg [31:0] stack [0:DEPTH-1];
reg [PTR_W-1:0] sp; // number of entries currently on the stack
reg [PTR_W-1:0] sp_q; // sp one cycle ago, for undo

wire is_jal      = (id_inst & `INST_JAL_MASK)  == `INST_JAL;
wire is_jalr     = (id_inst & `INST_JALR_MASK) == `INST_JALR;
wire rd_is_link  = (id_rd  == 5'd1) | (id_rd  == 5'd5);
wire rs1_is_link = (id_rs1 == 5'd1) | (id_rs1 == 5'd5);

wire is_call   = id_valid & (is_jal | is_jalr) & rd_is_link;
wire is_return = id_valid & is_jalr & rs1_is_link & ~rd_is_link;

wire fire = en & ~hold;

// The redirect is sent once, on the first cycle a return is in ID, whether or
// not it is admitted then (timing, 105 MHz: fire, i.e. the stall cone, used to
// gate the frontend redirect, its PC enable and queue flush). If ID is
// stalled, the return stays there (ID_clear only acts with ID_en) while the
// frontend refills from the target; when it is admitted, ID takes the
// target's first instruction. sp cannot move while the return sits in ID
// (only fire or undo move it; an undo also empties ID), so the predicted PC
// is the same on the admission cycle: predicted_o tells EX that this return
// was predicted, to that PC.
reg done_q;   // the redirect for ID's instruction was sent
always @(posedge clk or negedge rst_n) begin
    if (~rst_n)       done_q <= 1'b0;
    else if (id_load) done_q <= 1'b0;
    else              done_q <= done_q | predict_valid_o;
end
assign predicted_o     = is_return & (sp != {PTR_W{1'b0}});
assign predict_valid_o = predicted_o & ~done_q;
assign predict_pc_o    = stack[sp - 1'b1];

// The entry above the top, stack[sp], is written for every call in ID, not
// only when the push fires (timing: keeps en/hold, i.e. the stall cone, off
// the 32-bit write enables). Only sp obeys fire, and an entry at or above sp
// is never read before a firing push writes it again.
always @(posedge clk) begin
    if (is_call & ~undo & (sp != DEPTH[PTR_W-1:0]))
        stack[sp] <= id_pc_p4;
end

always @(posedge clk or negedge rst_n) begin
    if (~rst_n) begin
        sp   <= {PTR_W{1'b0}};
        sp_q <= {PTR_W{1'b0}};
    end else begin
        sp_q <= sp;
        if (undo) begin
            sp <= sp_q;
        end else if (fire) begin
            if (is_call) begin
                // Silently saturate on overflow (deeper call nesting than
                // DEPTH): the newest call's return address is simply not
                // tracked, so its eventual return falls back to the normal
                // EX-verified flush -- a missed prediction opportunity, not a
                // correctness risk.
                if (sp != DEPTH[PTR_W-1:0])
                    sp <= sp + 1'b1;
            end else if (is_return & (sp != {PTR_W{1'b0}})) begin
                sp <= sp - 1'b1;
            end
        end
    end
end

endmodule

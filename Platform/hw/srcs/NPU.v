`timescale 1ns / 1ps
// =============================================================================
// NPU.v -- BERT accelerator top (CUSTOM-0 command interface + AXI4 master)
//
// Command set (funct3):
//   0 REGW   reg[funct7] = rs1, reg[funct7+1] = rs2; returns rs1 + rs2 + funct7
//            (the course stub's scalar compute, checked by lab menu test `a`)
//   1 START  launch operation funct7 (1 GEMM, 2 LN, 3 ROWOP); returns immediately
//   2 WAIT   stall until the running op has finished; returns its cycle count
//   3 STATUS returns {y_max, y_min, 15'b0, busy}: the largest / smallest int8 the
//            last GEMM wrote (valid once it is done)
// Register map and op semantics: Platform/sw/project/npu.h
// =============================================================================
module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // Hardware coherence (non-AXI, to the CPU's D-cache): before the NPU
    // writes a 32-byte line, that line is invalidated in the D-cache.
    // coh_req_o may be raised at any time; the CPU side (Backend_top.v,
    // dcache_pro.v, MEM.v) takes it between its own D-cache accesses.
    output        coh_req_o,
    output [26:0] coh_line_o,     // byte address >> 5
    input         coh_ack_i,      // one-cycle pulse: line invalidated

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // Local reset tree (timing), as in CPU.v: asserted asynchronously,
    // released two clock edges after rst_n, replicated next to its loads.
    reg rst_n_q1;
    (* max_fanout = 100 *) reg npu_rst_n;   // 100 (was 300): timing, 105 MHz
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rst_n_q1 <= 1'b0; npu_rst_n <= 1'b0;     end
        else        begin rst_n_q1 <= 1'b1; npu_rst_n <= rst_n_q1; end
    end

    // ------------------------------------------------------------------
    // register file
    // ------------------------------------------------------------------
    reg [31:0] regs [0:31];
    integer i;

    localparam OP_GEMM  = 7'd1;
    localparam OP_LN = 7'd2;
    localparam OP_ROWOP = 7'd3;

    reg        op_busy;
    reg        wait_pend;
    reg [31:0] op_cycles;
    reg        gemm_start, ln_start, rowop_start;
    wire       gemm_done, ln_done, rowop_done;
    wire [7:0] g_ymin, g_ymax;

    // Timing (105 MHz): the command from the CPU is registered once here
    // before it writes regs / starts an engine (the CPU-to-NPU route left no
    // room for the decode). Launches still answer NPU_done on the same cycle
    // as before (decoded from funct3 alone); register writes answer one cycle
    // later, like status, with rs1 + rs2 + funct7 from the registered copies
    // (the adder stays off the CPU-to-NPU route). Every effect lands in
    // command order, so a later command (launch, status, wait) always sees it.
    reg        c_v;
    reg [ 2:0] c_f3;
    reg [ 6:0] c_f7;
    reg [31:0] c_rs1, c_rs2;
    always @(posedge clk or negedge npu_rst_n) begin
        if (!npu_rst_n) c_v <= 1'b0;
        else            c_v <= NPU_start;
    end
    always @(posedge clk) begin
        c_f3  <= funct3_i[2:0];
        c_f7  <= funct7_i[6:0];
        c_rs1 <= rs1_i;
        c_rs2 <= rs2_i;
    end
    wire fast_done = NPU_start && (funct3_i[2:0] == 3'd1);    // START

    always @(posedge clk or negedge npu_rst_n) begin
        if (!npu_rst_n) begin
            for (i = 0; i < 32; i = i + 1) regs[i] <= 32'd0;
            NPU_out <= 32'd0; NPU_done <= 1'b0;
            op_busy <= 1'b0; wait_pend <= 1'b0; op_cycles <= 32'd0;
            gemm_start <= 1'b0; ln_start <= 1'b0; rowop_start <= 1'b0;
        end else begin
            NPU_done    <= 1'b0;
            gemm_start  <= 1'b0;
            ln_start <= 1'b0;
            rowop_start <= 1'b0;
            if (op_busy) op_cycles <= op_cycles + 32'd1;
            if (gemm_done || ln_done || rowop_done) op_busy <= 1'b0;

            if (fast_done) begin
                NPU_out  <= 32'd0;
                NPU_done <= 1'b1;
            end
            if (c_v) begin
                case (c_f3)
                    3'd0: begin
                        NPU_out  <= c_rs1 + c_rs2 + {25'd0, c_f7};
                        NPU_done <= 1'b1;
                        regs[c_f7[4:0]] <= c_rs1;
                        if (c_f7[4:0] != 5'd31) regs[c_f7[4:0] + 5'd1] <= c_rs2;
                    end
                    3'd1: begin
                        if (!op_busy && (c_f7 == OP_GEMM || c_f7 == OP_LN ||
                                         c_f7 == OP_ROWOP)) begin
                            gemm_start  <= (c_f7 == OP_GEMM);
                            ln_start <= (c_f7 == OP_LN);
                            rowop_start <= (c_f7 == OP_ROWOP);
                            op_busy     <= 1'b1;
                            op_cycles   <= 32'd0;
                        end
                    end
                    3'd2: begin
                        wait_pend <= 1'b1;
                    end
                    default: begin
                        NPU_out  <= {g_ymax, g_ymin, 15'd0, op_busy};
                        NPU_done <= 1'b1;
                    end
                endcase
            end
            if (wait_pend && !op_busy && !gemm_start && !ln_start && !rowop_start) begin
                wait_pend <= 1'b0;
                NPU_out   <= op_cycles;
                NPU_done  <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------
    // engines (only one runs at a time; they share the AXI reader/writer,
    // the reader tags tell each engine which words are its own)
    // ------------------------------------------------------------------
    wire        rq_ready;
    wire        rd_valid, rd_idle;
    wire [31:0] rd_data;
    wire [ 2:0] rd_tag;
    wire [ 3:0] seg_space;
    wire        wr_idle;

    wire        g_rq_valid, e_rq_valid, r_rq_valid;
    wire [31:0] g_rq_addr, e_rq_addr, r_rq_addr;
    wire [19:0] g_rq_len, e_rq_len, r_rq_len;
    wire [ 2:0] g_rq_tag, e_rq_tag, r_rq_tag;
    wire        g_seg_valid, e_seg_valid, r_seg_valid;
    wire [31:0] g_seg_addr, e_seg_addr, r_seg_addr;
    wire [ 3:0] g_seg_nbytes, e_seg_nbytes, r_seg_nbytes;
    wire [63:0] g_seg_data, e_seg_data, r_seg_data;

    wire        rq_valid   = g_rq_valid | e_rq_valid | r_rq_valid;
    wire [31:0] rq_addr    = e_rq_valid ? e_rq_addr : r_rq_valid ? r_rq_addr : g_rq_addr;
    wire [19:0] rq_len     = e_rq_valid ? e_rq_len  : r_rq_valid ? r_rq_len  : g_rq_len;
    wire [ 2:0] rq_tag     = e_rq_valid ? e_rq_tag  : r_rq_valid ? r_rq_tag  : g_rq_tag;
    wire        seg_valid  = g_seg_valid | e_seg_valid | r_seg_valid;
    wire [31:0] seg_addr   = e_seg_valid ? e_seg_addr   : r_seg_valid ? r_seg_addr   : g_seg_addr;
    wire [ 3:0] seg_nbytes = e_seg_valid ? e_seg_nbytes : r_seg_valid ? r_seg_nbytes : g_seg_nbytes;
    wire [63:0] seg_data   = e_seg_valid ? e_seg_data   : r_seg_valid ? r_seg_data   : g_seg_data;

    // LN engine <-> GEMM X banks (region B): y written, a or b read
    wire        e_xb_v;
    wire [ 4:0] e_xb_bank;
    wire [11:0] e_xb_wa;
    wire [31:0] e_xb_wd;
    wire [ 6:0] e_xb_w;             // ... and compared with a reference row
    wire [ 2:0] e_xb_p;
    wire        e_xb_r0, e_xb_ref, e_ref_we;
    wire [ 6:0] e_ref_a;
    wire [31:0] e_ref_d;
    wire        e_xr_v, e_xr_qv;
    wire [ 4:0] e_xr_bank;
    wire [11:0] e_xr_ra;
    wire [31:0] e_xr_q;

    npu_rowop u_rowop (
        .clk(clk), .rst_n(npu_rst_n), .start(rowop_start), .done(rowop_done),
        .cfg_x_addr(regs[0]), .cfg_x_stride(regs[1]),
        .cfg_y_addr(regs[4]), .cfg_y_stride(regs[5]),
        .cfg_lut_addr(regs[6]), .cfg_flags(regs[7]),
        .cfg_m(regs[8]), .cfg_n(regs[10]),
        .rq_valid(r_rq_valid), .rq_ready(rq_ready), .rq_addr(r_rq_addr), .rq_len(r_rq_len), .rq_tag(r_rq_tag),
        .rd_valid(rd_valid), .rd_data(rd_data), .rd_tag(rd_tag), .rd_idle(rd_idle),
        .seg_valid(r_seg_valid), .seg_addr(r_seg_addr), .seg_nbytes(r_seg_nbytes), .seg_data(r_seg_data),
        .seg_space(seg_space), .wr_idle(wr_idle)
    );

    npu_ln u_ln (
        .clk(clk), .rst_n(npu_rst_n), .start(ln_start), .done(ln_done),
        .cfg_a_addr(regs[0]), .cfg_a_stride(regs[1]),
        .cfg_b_addr(regs[2]), .cfg_b_stride(regs[3]),
        .cfg_y_addr(regs[4]), .cfg_y_stride(regs[5]),
        .cfg_p_addr(regs[6]), .cfg_flags(regs[7]),
        .cfg_t_addr(regs[9]),
        .cfg_m(regs[8]), .cfg_n(regs[10]),
        .rq_valid(e_rq_valid), .rq_ready(rq_ready), .rq_addr(e_rq_addr), .rq_len(e_rq_len), .rq_tag(e_rq_tag),
        .rd_valid(rd_valid), .rd_data(rd_data), .rd_tag(rd_tag), .rd_idle(rd_idle),
        .seg_valid(e_seg_valid), .seg_addr(e_seg_addr), .seg_nbytes(e_seg_nbytes), .seg_data(e_seg_data),
        .seg_space(seg_space), .wr_idle(wr_idle),
        .xbo_v(e_xb_v), .xbo_bank(e_xb_bank), .xbo_wa(e_xb_wa), .xbo_wd(e_xb_wd),
        .xbo_w(e_xb_w), .xbo_p(e_xb_p), .xbo_r0(e_xb_r0), .xbo_ref(e_xb_ref),
        .ref_we(e_ref_we), .ref_a(e_ref_a), .ref_d(e_ref_d),
        .xbr_v(e_xr_v), .xbr_bank(e_xr_bank), .xbr_ra(e_xr_ra), .xbr_q_v(e_xr_qv), .xbr_q(e_xr_q)
    );

    npu_gemm u_gemm (
        .clk(clk), .rst_n(npu_rst_n), .start(gemm_start), .done(gemm_done),
        .cfg_x_addr(regs[0]),  .cfg_x_stride(regs[1]),
        .cfg_w_addr(regs[2]),  .cfg_w_stride(regs[3]),
        .cfg_y_addr(regs[4]),  .cfg_y_stride(regs[5]),
        .cfg_b_addr(regs[6]),  .cfg_flags(regs[7]),
        .cfg_m(regs[8]), .cfg_k(regs[9]), .cfg_n(regs[10]),
        .cfg_x_off(regs[11]), .cfg_w_off(regs[12]),
        .cfg_mult(regs[13]), .cfg_shift(regs[14]), .cfg_zp(regs[15]),
        .cfg_act_min(regs[16]), .cfg_act_max(regs[17]),
        .cfg_gap(regs[31][11:8]),
        .cfg_ys_addr(regs[18]), .cfg_ys_add(regs[19]), .cfg_ys_mult(regs[20]),
        .cfg_ys_shift(regs[21]), .cfg_ys_zp(regs[22]), .y_min(g_ymin), .y_max(g_ymax),
        .rq_valid(g_rq_valid), .rq_ready(rq_ready), .rq_addr(g_rq_addr), .rq_len(g_rq_len), .rq_tag(g_rq_tag),
        .rd_valid(rd_valid), .rd_data(rd_data), .rd_tag(rd_tag), .rd_idle(rd_idle),
        .seg_valid(g_seg_valid), .seg_addr(g_seg_addr), .seg_nbytes(g_seg_nbytes), .seg_data(g_seg_data),
        .seg_space(seg_space), .wr_idle(wr_idle),
        .ext_xb_v(e_xb_v), .ext_xb_bank(e_xb_bank), .ext_xb_wa(e_xb_wa), .ext_xb_wd(e_xb_wd),
        .ext_xb_w(e_xb_w), .ext_xb_p(e_xb_p), .ext_xb_r0(e_xb_r0), .ext_xb_ref(e_xb_ref),
        .ref_we(e_ref_we), .ref_a(e_ref_a), .ref_d(e_ref_d),
        .ext_rd_v(e_xr_v), .ext_rd_bank(e_xr_bank), .ext_rd_ra(e_xr_ra), .ext_rq_v(e_xr_qv), .ext_rq(e_xr_q)
    );

    npu_axi_rd u_rd (
        .clk(clk), .rst_n(npu_rst_n),
        .max_out(regs[31][4:0] == 5'd0 ? 5'd16 : regs[31][4:0]),
        .req_valid(rq_valid), .req_ready(rq_ready), .req_addr(rq_addr), .req_len(rq_len), .req_tag(rq_tag),
        .out_valid(rd_valid), .out_data(rd_data), .out_tag(rd_tag), .idle(rd_idle),
        .M_AXI_ARADDR(M_AXI_ARADDR), .M_AXI_ARLEN(M_AXI_ARLEN), .M_AXI_ARVALID(M_AXI_ARVALID),
        .M_AXI_ARREADY(M_AXI_ARREADY), .M_AXI_RDATA(M_AXI_RDATA), .M_AXI_RLAST(M_AXI_RLAST),
        .M_AXI_RVALID(M_AXI_RVALID), .M_AXI_RREADY(M_AXI_RREADY)
    );

    wire wr_coh_req;
    assign coh_req_o = wr_coh_req;

    npu_axi_wr u_wr (
        .clk(clk), .rst_n(npu_rst_n),
        .seg_valid(seg_valid), .seg_addr(seg_addr), .seg_nbytes(seg_nbytes), .seg_data(seg_data),
        .burst_sel(regs[31][6:5]), .seg_space(seg_space), .idle(wr_idle),
        .coh_req(wr_coh_req), .coh_line(coh_line_o), .coh_ack(coh_ack_i),
        .M_AXI_AWADDR(M_AXI_AWADDR), .M_AXI_AWLEN(M_AXI_AWLEN), .M_AXI_AWVALID(M_AXI_AWVALID),
        .M_AXI_AWREADY(M_AXI_AWREADY), .M_AXI_WDATA(M_AXI_WDATA), .M_AXI_WSTRB(M_AXI_WSTRB),
        .M_AXI_WLAST(M_AXI_WLAST), .M_AXI_WVALID(M_AXI_WVALID), .M_AXI_WREADY(M_AXI_WREADY),
        .M_AXI_BVALID(M_AXI_BVALID), .M_AXI_BREADY(M_AXI_BREADY)
    );
endmodule

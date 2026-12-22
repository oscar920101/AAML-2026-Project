`timescale 1ns / 1ps
// =============================================================================
// tb_npu.v -- NPU testbench with a randomized AXI4 memory model
// Inputs (from gen_tests): mem32.hex, cfg.hex, exp32.hex
// =============================================================================
module tb_npu;
    parameter NCASES   = 24;     // set by run.sh from gen_tests' ncases.txt
    parameter MEM_SIZE = 1 << 26;
    parameter EXP_SIZE = 1 << 24;
    parameter STALL    = 1;      // randomize ready/valid

    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    // CPU side
    reg  [31:0] rs1, rs2, f7;
    reg  [ 3:0] f3;
    reg         start = 0;
    wire [31:0] npu_out;
    wire        npu_done;

    // AXI
    wire [31:0] awaddr, wdata, araddr;
    wire [ 7:0] awlen, arlen;
    wire [ 3:0] wstrb;
    wire        awvalid, wlast, wvalid, bready, arvalid, rready;
    reg         awready = 0, wready = 0, bvalid = 0, arready = 0, rvalid = 0, rlast = 0;
    reg  [31:0] rdata = 0;

    // D-cache coherence port
    wire        coh_req;
    wire [26:0] coh_line;
    reg         coh_ack = 0;

    NPU dut (
        .clk(clk), .rst_n(rst_n),
        .rs1_i(rs1), .rs2_i(rs2), .NPU_out(npu_out), .NPU_start(start), .NPU_done(npu_done),
        .funct3_i(f3), .funct7_i(f7),
        .coh_req_o(coh_req), .coh_line_o(coh_line), .coh_ack_i(coh_ack),
        .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen), .M_AXI_AWSIZE(), .M_AXI_AWBURST(),
        .M_AXI_AWLOCK(), .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(awvalid), .M_AXI_AWREADY(awready),
        .M_AXI_WDATA(wdata), .M_AXI_WSTRB(wstrb), .M_AXI_WLAST(wlast), .M_AXI_WVALID(wvalid),
        .M_AXI_WREADY(wready),
        .M_AXI_BRESP(2'b00), .M_AXI_BVALID(bvalid), .M_AXI_BREADY(bready),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(arvalid), .M_AXI_ARREADY(arready),
        .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(rlast),
        .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    // 32 bytes per element: xsim needs about 56 bytes per array element, so a
    // byte array of 64 MB took 4.7 GB. Bytes gen_tests never set stay X.
    reg [255:0] mem [0:MEM_SIZE/32-1];
    reg [31:0] cfg [0:NCASES*35-1];
    reg [255:0] expv [0:EXP_SIZE/32-1];
    function [7:0] memb; input [31:0] a; memb = mem[a >> 5][8*(a & 31) +: 8]; endfunction
    function [7:0] expb; input [31:0] a; expb = expv[a >> 5][8*(a & 31) +: 8]; endfunction
    integer errors = 0;

    function [31:0] off; input [31:0] a; off = a & (MEM_SIZE - 1); endfunction

    // ---------------- AR / R ----------------
    reg [31:0] arq_a [0:15];
    reg [ 8:0] arq_l [0:15];
    integer arq_wp = 0, arq_rp = 0;
    reg [31:0] r_addr; reg [8:0] r_left; reg r_busy = 0;
    always @(posedge clk) begin
        arready <= STALL ? ($random & 1) : 1;
        if (arvalid && arready) begin
            if ((araddr & 3) != 0) begin $display("ERROR: unaligned ARADDR %h", araddr); errors = errors + 1; end
            if (((araddr & 32'hFFF) + (arlen + 1) * 4) > 4096) begin
                $display("ERROR: AR crosses 4KB %h len %d", araddr, arlen); errors = errors + 1; end
            arq_a[arq_wp % 16] = araddr; arq_l[arq_wp % 16] = arlen + 1; arq_wp = arq_wp + 1;
        end
        if (rvalid && rready) begin
            r_addr = r_addr + 4; r_left = r_left - 1;
            if (r_left == 0) r_busy = 0;
        end
        if (!r_busy && arq_rp != arq_wp) begin
            r_addr = arq_a[arq_rp % 16]; r_left = arq_l[arq_rp % 16]; arq_rp = arq_rp + 1; r_busy = 1;
        end
        if (r_busy) begin
            if (!rvalid || rready) rvalid <= STALL ? (($random & 3) != 0) : 1;
        end else begin
            rvalid <= 0;
        end
    end
    // not always @(*): that makes xsim watch every element of mem (slow). negedge: picks up a write to the word that is waiting.
    always @(negedge clk or r_addr or r_left) begin
        rdata = mem[off(r_addr) >> 5][8*(r_addr & 28) +: 32];
        rlast = (r_left == 1);
    end

    // ---------------- D-cache coherence model ----------------
    // Acks each line request after a random delay (one-cycle pulse) and
    // records the line; every AXI write burst must only touch lines that
    // were invalidated earlier in the same case.
    localparam NLINES = MEM_SIZE / 32;
    reg [255:0] inv_done [0:NLINES/256-1];
    integer coh_reqs = 0, li, l_lo, l_hi;
    always @(posedge clk) begin
        coh_ack <= coh_req && !coh_ack && (STALL ? (($random & 3) == 0) : 1);
        if (coh_req && coh_ack) begin
            inv_done[(coh_line & (NLINES - 1)) >> 8][coh_line & 255] = 1'b1;   // line within MEM_SIZE
            coh_reqs = coh_reqs + 1;
        end
    end
    always @(posedge clk) begin
        if (awvalid && awready) begin
            l_lo = off(awaddr) >> 5;
            l_hi = (off(awaddr) + 4 * awlen + 3) >> 5;
            if (l_hi >= NLINES) l_hi = NLINES - 1;
            for (li = l_lo; li <= l_hi; li = li + 1)
                if (inv_done[li >> 8][li & 255] !== 1'b1) begin
                    $display("ERROR: write to line %0d (addr %h) before its invalidation", li, awaddr);
                    errors = errors + 1;
                end
        end
    end

    // ---------------- AW / W / B ----------------
    // AW queue: 64 deep, with back-pressure (AWREADY low) when nearly full,
    // like a real interconnect (the NPU may have many bursts outstanding)
    reg [31:0] awq_a [0:63];
    reg [ 8:0] awq_l [0:63];
    integer awq_wp = 0, awq_rp = 0, b_pend = 0;
    reg [31:0] w_addr; reg [8:0] w_left; reg w_busy = 0;
    integer bi;
    always @(posedge clk) begin
        awready <= (awq_wp - awq_rp < 60) && (STALL ? ($random & 1) : 1);
        if (awvalid && awready) begin
            if ((awaddr & 3) != 0) begin $display("ERROR: unaligned AWADDR %h", awaddr); errors = errors + 1; end
            if (((awaddr & 32'hFFF) + (awlen + 1) * 4) > 4096) begin
                $display("ERROR: AW crosses 4KB"); errors = errors + 1; end
            awq_a[awq_wp % 64] = awaddr; awq_l[awq_wp % 64] = awlen + 1; awq_wp = awq_wp + 1;
        end
        if (wvalid && wready) begin
            if (!w_busy) begin $display("ERROR: W beat without AW"); errors = errors + 1; end
            for (bi = 0; bi < 4; bi = bi + 1)
                if (wstrb[bi]) mem[off(w_addr) >> 5][8*((w_addr & 28) + bi) +: 8] = wdata[8*bi +: 8];
            if (wlast != (w_left == 1)) begin $display("ERROR: WLAST mismatch"); errors = errors + 1; end
            w_addr = w_addr + 4; w_left = w_left - 1;
            if (w_left == 0) begin w_busy = 0; b_pend = b_pend + 1; end
        end
        if (!w_busy && awq_rp != awq_wp) begin
            w_addr = awq_a[awq_rp % 64]; w_left = awq_l[awq_rp % 64]; awq_rp = awq_rp + 1; w_busy = 1;
        end
        wready <= w_busy && (STALL ? (($random & 3) != 0) : 1);
        if (bvalid && bready) b_pend = b_pend - 1;
        bvalid <= (b_pend > 0) && (STALL ? ($random & 1) : 1);
    end

    // ---------------- CPU command driver ----------------
    task cmd(input [3:0] fn3, input [31:0] fn7, input [31:0] a, input [31:0] b, output [31:0] res);
        begin
            @(posedge clk);
            f3 <= fn3; f7 <= fn7; rs1 <= a; rs2 <= b; start <= 1;
            @(posedge clk);
            start <= 0;
            while (!npu_done) @(posedge clk);
            res = npu_out;
        end
    endtask

    integer c, i, eoff, yoff, ylen, bad, r;
    reg [31:0] res, st;
    reg [7:0] got_b, exp_b;
    // +FIRST=a +LAST=b: only cases a..b (default: all). +PRE=p: case p before
    // them (checked too). A packed GEMM with an odd N reads a W channel nobody
    // needs; if nobody wrote that bank yet it is X, and the DSP model then makes
    // the whole product X. A packed case with N >= 16 in front avoids that.
    integer first = 0, last = NCASES - 1, pre = -1, ci, cj;
    initial begin
        if ($value$plusargs("FIRST=%d", first)) ;
        if ($value$plusargs("LAST=%d", last)) ;
        if ($value$plusargs("PRE=%d", pre)) ;
        $readmemh("mem32.hex", mem);
        $readmemh("cfg.hex", cfg);
        $readmemh("exp32.hex", expv);
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);
        for (ci = (pre >= 0) ? first - 1 : first; ci <= last; ci = ci + 1) begin
            c = (ci < first) ? pre : ci;
            eoff = 0;
            for (cj = 0; cj < c; cj = cj + 1) eoff = eoff + cfg[cj*35 + 33];
            for (r = 0; r < 32; r = r + 2) begin
                cmd(0, r, cfg[c*35 + r], cfg[c*35 + r + 1], res);
                // REGW returns rs1 + rs2 + funct7 (the course stub's compute)
                if (res !== cfg[c*35 + r] + cfg[c*35 + r + 1] + r) begin
                    $display("REGW return mismatch: case %0d reg %0d got %h", c, r, res);
                    errors = errors + 1;
                end
            end
            for (i = 0; i < NLINES / 256; i = i + 1) inv_done[i] = 256'd0;
            coh_reqs = 0;
            cmd(1, cfg[c*35 + 34], 0, 0, res);
            cmd(2, 0, 0, 0, res);
            yoff = cfg[c*35 + 32]; ylen = cfg[c*35 + 33];
            bad = 0;
            // STATUS: idle, and the GEMM's largest / smallest Y (gen_tests puts
            // the expected ones into the unused register 30)
            cmd(3, 0, 0, 0, st);
            if (st[0] || (cfg[c*35 + 34] == 1 && cfg[c*35 + 30][0] && st[31:16] !== cfg[c*35 + 30][31:16])) begin
                $display("  case %0d STATUS %h exp %h", c, st, cfg[c*35 + 30]);
                bad = bad + 1;
            end
            for (i = 0; i < ylen; i = i + 1) begin
                got_b = memb(yoff + i);
                exp_b = expb(eoff + i);
                if (got_b !== exp_b) begin
                    if (bad < 8) $display("  case %0d mismatch @%0d: got %h exp %h", c, i, got_b, exp_b);
                    bad = bad + 1;
                end
            end
            $display("case %0d: op=%0d M=%0d K=%0d N=%0d flags=%0d cycles=%0d mismatches=%0d coh_lines=%0d",
                     c, cfg[c*35+34], cfg[c*35+8], cfg[c*35+9], cfg[c*35+10], cfg[c*35+7], res, bad,
                     coh_reqs);
            errors = errors + bad;
        end
        if (errors == 0) $display("ALL TESTS PASSED");
        else             $display("FAILED: %0d errors", errors);
        $finish;
    end

    initial begin
        #200000000;
        $display("TIMEOUT");
        $display("gemm: busy=%b rqs=%0d sq_g=%0d sq_fin=%b credits=%0d inflight=%0d rq_busy=%b rd_idle=%b wr_idle=%b",
                 dut.u_gemm.busy, dut.u_gemm.rqs, dut.u_gemm.sq_g, dut.u_gemm.sq_fin,
                 dut.u_gemm.credits, dut.u_gemm.inflight, dut.u_gemm.rq_busy,
                 dut.rd_idle, dut.wr_idle);
        $display("wr: wp=%0d ivp=%0d awp=%0d rp=%0d cb_v=%b coh_req=%b iv_half=%b aw_second=%b awvalid=%b wvalid=%b w_active=%b aw_ahead=%0d b_pend=%0d",
                 dut.u_wr.wp, dut.u_wr.ivp, dut.u_wr.awp, dut.u_wr.rp, dut.u_wr.cb_v,
                 dut.u_wr.coh_req, dut.u_wr.iv_half, dut.u_wr.aw_second,
                 dut.u_wr.M_AXI_AWVALID, dut.u_wr.M_AXI_WVALID, dut.u_wr.w_active,
                 dut.u_wr.aw_ahead, dut.u_wr.b_pend);
        $finish;
    end
endmodule

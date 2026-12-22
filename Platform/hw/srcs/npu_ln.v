`timescale 1ns / 1ps
// =============================================================================
// npu_ln.v -- streaming int8 LayerNorm engine (op 2)
//
// One launch computes a whole LayerNorm of M rows x N columns, with its
// residual ADD, 4 elements per cycle and one row every N/4 cycles:
//   x  = ADD(a, b)                      stage 1   (also s = row sum of x)
//   m  = MEAN(x)                        search 1  (threshold search on s)
//   q  = SQD(x, m)                      stage 2   (also s2 = row sum of q)
//   r  = RSQRT(MEAN(q) + eps)           search 2  (threshold search on s2)
//   rg = MUL(r, gamma), ms = MUL(m, rg), xs = MUL(x, rg),
//   t  = SUB(beta, ms), y = ADD(xs, t)  stage 3
// The three stages work on three different rows at the same time.
//
// Every step is an int8 -> int8 function of at most two int8 values. The
// hardware uses a cheap fixed-point form of it; the driver builds the
// constants and checks the form against TFLM's arithmetic for every input
// pair (ln_params.cc), so the results are exactly TFLM's:
//   ADD / SUB: clamp8((Uh[u>>4] + Ul[u&15] + Vh[v>>4] + Vl[v&15]) >> 18)
//   MUL      : clamp8((R[u] * (v + ov) + (negative product ? Cn : Cp)) >> S),
//              S = 23 (rg, ms) or 19 (xs)
//   SQD      : TFLM's (64 * (x + ox) + L[m])^2 * Mq, expanded, X = x + ox:
//              clamp8((Mq * X^2 + 32 * Rq[m] * X + 16 * Kq[m] + 256 * Cq) >> 30)
// COPY (flags[5]): y = a, no parameters (row gather with the A row table).
//
// Parameter block (32-bit words, read from cfg_p_addr at the start):
//      0.. 255  {Rq[14:0], T[16:0]}   T[k] = least s with m >= k - 127
//    256.. 511  {Kq[14:0], U[16:0]}   U: thresholds of s2 for the r steps
//    512.. 767  {Rq[21:15], Rms[24:0]}
//    768..1023  {Kq[21:15], Rrg[24:0]}
//               T, U sorted, unused entries 65535; Rq (signed), Kq (unsigned),
//               Rms by m + 128, Rrg by r step
//   1024..1279  Rxs[rg] (25 bit), index rg + 128
//   1280..1407  gamma (N bytes), 1408..1535 beta (N bytes)
//   1536..1727  12 tables of 16 x 27 bit: ADD Ah Al Bh Bl, SUB beta-h beta-l
//               ms-h ms-l, ADD xs-h xs-l t-h t-l (h index = value[7:4])
//   1728..1737  ogamma, org, ox (MUL input offsets, 9 bit), Crg_p, Crg_n,
//               Cms_p, Cms_n, Cxs_p, Cxs_n (value >> 8), Mq
//   1738        Cq
//   1739..1866  only with flag [8]: the reference row (N bytes) for the GEMM
// flags: [0] A once (one row for all) [1] B once [2] A / [3] B from X bank
//   region B instead of memory (not both) [4] A row table: row r of A at
//   T[r], T = cfg_t_addr [5] COPY [6] y also into X bank region B
//   [7] y not written to memory [8] REF (with [6]): the block carries a
//   reference row; the GEMM keeps it and notes where y differs from it
// N: a multiple of 8, 256..512 (COPY: 8..512). M <= 125 with X banks or the
// row table.
// =============================================================================
module npu_ln (
    input             clk,
    input             rst_n,
    input             start,
    output reg        done,
    input      [31:0] cfg_a_addr,
    input      [31:0] cfg_a_stride,
    input      [31:0] cfg_b_addr,
    input      [31:0] cfg_b_stride,
    input      [31:0] cfg_y_addr,
    input      [31:0] cfg_y_stride,
    input      [31:0] cfg_p_addr,
    input      [31:0] cfg_t_addr,
    input      [31:0] cfg_flags,
    input      [31:0] cfg_m,
    input      [31:0] cfg_n,
    // read engine
    output reg        rq_valid,
    input             rq_ready,
    output reg [31:0] rq_addr,
    output reg [19:0] rq_len,
    output reg [ 2:0] rq_tag,
    input             rd_valid,
    input      [31:0] rd_data,
    input      [ 2:0] rd_tag,
    input             rd_idle,
    // write engine
    output reg        seg_valid,
    output reg [31:0] seg_addr,
    output     [ 3:0] seg_nbytes,
    output reg [63:0] seg_data,
    input      [ 3:0] seg_space,
    input             wr_idle,
    // GEMM X banks: writes of y, and reads (data in order, fixed latency)
    output reg        xbo_v,
    output reg [ 4:0] xbo_bank,
    output reg [11:0] xbo_wa,
    output reg [31:0] xbo_wd,
    output reg [ 6:0] xbo_w,         // ... word in the row, pass, first row of it
    output reg [ 2:0] xbo_p,
    output reg        xbo_r0,
    output reg        xbo_ref,       // ... compare it with the reference row
    output reg        ref_we,        // reference row load
    output reg [ 6:0] ref_a,
    output reg [31:0] ref_d,
    output reg        xbr_v,
    output reg [ 4:0] xbr_bank,
    output reg [11:0] xbr_ra,
    input             xbr_q_v,
    input      [31:0] xbr_q
);
    localparam TAG_P = 3'd4, TAG_A = 3'd5, TAG_B = 3'd6, TAG_T = 3'd7;
    localparam NPAR = 1739, NREF = 128;
    assign seg_nbytes = 4'd8;

    function [7:0] clamp10;              // 10-bit signed -> int8
        input signed [9:0] v;
        clamp10 = (v > 10'sd127) ? 8'h7F : (v < -10'sd128) ? 8'h80 : v[7:0];
    endfunction

    // ------------------------------------------------------------------
    // op setup
    // ------------------------------------------------------------------
    reg        busy;
    reg        fa1, fb1, fab, fbb, ftab, fcp, fxb, fnw, frf;
    reg [10:0] np;                       // words of the parameter block
    reg [12:0] M;
    reg [ 7:0] NW;                       // words per row, 32..128
    always @(posedge clk) if (start) begin
        {frf, fnw, fxb, fcp, ftab, fbb, fab, fb1, fa1} <= cfg_flags[8:0];
        np <= cfg_flags[8] ? NPAR + NREF : NPAR;
        M  <= cfg_m[12:0];
        NW <= cfg_n[9:2];
    end

    // ------------------------------------------------------------------
    // requests: parameters, row table, then the rows of A and B in turn.
    // The row buffers hold 4 rows; s1_done = rows stage 1 has read.
    // ------------------------------------------------------------------
    reg [12:0] s1_done;
    reg [12:0] ra_n, rb_n;               // rows requested (or skipped)
    reg [31:0] ra_p, rb_p;
    reg        rqp, rqt;                 // parameter / table request pending
    reg        rq_t;                     // take turns: 1 = B next
    reg        tab_ok;                   // row table loaded
    reg [31:0] tab_q;
    reg        tab_qv;                   // tab_q is the entry of row ra_n
    wire ra_fin  = (ra_n == M) || fab || (fa1 && ra_n != 0);
    wire rb_fin  = (rb_n == M) || fbb || fcp || (fb1 && rb_n != 0);
    wire ra_room = (ra_n - s1_done) < 13'd4;
    wire rb_room = (rb_n - s1_done) < 13'd4;
    wire ra_go   = !ra_fin && ra_room && (!ftab || tab_qv);
    wire rb_go   = !rb_fin && rb_room;
    wire pick_b  = rb_go && (rq_t || !ra_go);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rq_valid <= 1'b0; rq_addr <= 0; rq_len <= 0; rq_tag <= TAG_P;
            ra_n <= 0; rb_n <= 0; ra_p <= 0; rb_p <= 0;
            rqp <= 1'b0; rqt <= 1'b0; rq_t <= 1'b0; tab_qv <= 1'b0;
        end else if (start) begin
            rq_valid <= 1'b0;
            ra_n <= 0; rb_n <= 0; ra_p <= cfg_a_addr; rb_p <= cfg_b_addr;
            rqp <= !cfg_flags[5]; rqt <= cfg_flags[4]; rq_t <= 1'b0; tab_qv <= 1'b0;
        end else begin
            tab_qv <= tab_ok;
            if (rq_valid && rq_ready) rq_valid <= 1'b0;
            if (busy && (!rq_valid || rq_ready)) begin
                if (rqp) begin
                    rqp <= 1'b0;
                    rq_valid <= 1'b1; rq_addr <= cfg_p_addr; rq_len <= {7'd0, np, 2'b00}; rq_tag <= TAG_P;
                end else if (rqt) begin
                    rqt <= 1'b0;
                    rq_valid <= 1'b1; rq_addr <= cfg_t_addr; rq_len <= {5'd0, M, 2'b00}; rq_tag <= TAG_T;
                end else if (pick_b) begin
                    rq_valid <= 1'b1; rq_addr <= rb_p; rq_len <= {10'd0, NW, 2'b00}; rq_tag <= TAG_B;
                    rb_p <= rb_p + cfg_b_stride;
                    rb_n <= rb_n + 13'd1;
                    rq_t <= 1'b0;
                end else if (ra_go) begin
                    rq_valid <= 1'b1; rq_addr <= ftab ? tab_q : ra_p;
                    rq_len <= {10'd0, NW, 2'b00}; rq_tag <= TAG_A;
                    ra_p <= ra_p + cfg_a_stride;
                    ra_n <= ra_n + 13'd1;
                    rq_t <= 1'b1;
                    tab_qv <= 1'b0;
                end
            end
        end
    end

    // read bus registered once
    reg        d_v;
    reg [ 2:0] d_tag;
    reg [31:0] d_q;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) d_v <= 1'b0; else d_v <= rd_valid && busy;
    always @(posedge clk) begin d_tag <= rd_tag; d_q <= rd_data; end

    // row table
    (* ram_style = "distributed" *) reg [31:0] tab [0:127];
    reg [6:0] tab_wp;
    always @(posedge clk) begin
        if (d_v && d_tag == TAG_T) tab[tab_wp] <= d_q;
        tab_q <= tab[ra_n[6:0]];
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin tab_wp <= 0; tab_ok <= 1'b0; end
        else if (start) begin tab_wp <= 0; tab_ok <= 1'b0; end
        else if (d_v && d_tag == TAG_T) begin
            tab_wp <= tab_wp + 7'd1;
            if (tab_wp == M[6:0] - 7'd1) tab_ok <= 1'b1;
        end

    // ------------------------------------------------------------------
    // parameter load
    // ------------------------------------------------------------------
    reg [10:0] p_a;
    reg        p_ok;
    wire       p_we = d_v && (d_tag == TAG_P);
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin p_a <= 0; p_ok <= 1'b0; end
        else if (start) begin p_a <= 0; p_ok <= cfg_flags[5]; end
        else if (p_we) begin
            p_a <= p_a + 11'd1;
            if (p_a == np - 11'd1) p_ok <= 1'b1;
        end
    // one more register: the tables are spread over the engine
    reg        pw_v;
    reg [10:0] pw_a;
    reg [31:0] pw_d;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) pw_v <= 1'b0; else pw_v <= p_we;
    always @(posedge clk) begin pw_a <= p_a; pw_d <= d_q; end
    wire       pw_c = pw_v && (pw_a[10:4] == 7'd108);          // 1728..1743
    wire [11:0] pw_s;                                          // small table select
    genvar gt;
    generate for (gt = 0; gt < 12; gt = gt + 1) begin : g_ps
        assign pw_s[gt] = pw_v && (pw_a[10:4] == 7'd96 + gt);
    end endgenerate
    reg signed [ 8:0] c_og, c_org, c_ox;
    reg signed [24:0] c_rgp, c_rgn, c_msp, c_msn, c_xsp, c_xsn;  // C >> 8
    reg        [23:0] c_mq;
    reg signed [31:0] c_cq;
    always @(posedge clk) if (pw_c) case (pw_a[3:0])
        4'd0: c_og  <= pw_d[8:0];
        4'd1: c_org <= pw_d[8:0];
        4'd2: c_ox  <= pw_d[8:0];
        4'd3: c_rgp <= pw_d[24:0];
        4'd4: c_rgn <= pw_d[24:0];
        4'd5: c_msp <= pw_d[24:0];
        4'd6: c_msn <= pw_d[24:0];
        4'd7: c_xsp <= pw_d[24:0];
        4'd8: c_xsn <= pw_d[24:0];
        4'd9: c_mq  <= pw_d[23:0];
        4'd10: c_cq <= pw_d;
        default: ;
    endcase

    // the reference row goes to the GEMM (1739 = 1728 + 11)
    wire [10:0] pw_r = pw_a - 11'd1739;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) ref_we <= 1'b0; else ref_we <= pw_v && (pw_a >= 11'd1739);
    always @(posedge clk) begin ref_a <= pw_r[6:0]; ref_d <= pw_d; end

    // ------------------------------------------------------------------
    // X bank reads (row i in bank i % 25 at 3072 + (i / 25) * NW)
    // ------------------------------------------------------------------
    reg        bk_run;
    reg [12:0] bk_n;
    reg [ 6:0] bk_w;
    reg [ 4:0] bk_r;
    reg [11:0] bk_b;
    wire       bk_on = fab || fbb;
    wire       bk_ok = (bk_n != M) && ((bk_n - s1_done) < 13'd4);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xbr_v <= 1'b0; xbr_bank <= 0; xbr_ra <= 0;
            bk_run <= 1'b0; bk_n <= 0; bk_w <= 0; bk_r <= 0; bk_b <= 0;
        end else if (start) begin
            xbr_v <= 1'b0; bk_run <= 1'b0; bk_n <= 0; bk_w <= 0; bk_r <= 0; bk_b <= 12'd3072;
        end else begin
            xbr_v <= 1'b0;
            if (busy && bk_on && (bk_run || bk_ok)) begin
                xbr_v    <= 1'b1;
                xbr_bank <= bk_r;
                xbr_ra   <= bk_b + {5'd0, bk_w};
                bk_run   <= 1'b1;
                bk_w     <= bk_w + 7'd1;
                if ({1'b0, bk_w} == NW - 8'd1) begin
                    bk_run <= 1'b0;
                    bk_w   <= 0;
                    bk_n   <= bk_n + 13'd1;
                    if (bk_r == 5'd24) begin
                        bk_r <= 0;
                        bk_b <= bk_b + {4'd0, NW};
                    end else begin
                        bk_r <= bk_r + 5'd1;
                    end
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // row buffers of A and B: 4 rows x 128 words
    // ------------------------------------------------------------------
    reg         wa_v, wb_v;
    reg  [ 8:0] wa_a, wb_a;
    reg  [31:0] wa_d, wb_d;
    reg  [12:0] la_n, lb_n;              // rows loaded
    reg  [ 6:0] la_w, lb_w;
    wire        ia = fab ? xbr_q_v : (d_v && d_tag == TAG_A);
    wire        ib = fbb ? xbr_q_v : (d_v && d_tag == TAG_B);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wa_v <= 1'b0; wb_v <= 1'b0; la_n <= 0; lb_n <= 0; la_w <= 0; lb_w <= 0;
        end else if (start) begin
            wa_v <= 1'b0; wb_v <= 1'b0; la_n <= 0; lb_n <= 0; la_w <= 0; lb_w <= 0;
        end else begin
            wa_v <= ia; wb_v <= ib;
            if (ia) begin
                la_w <= la_w + 7'd1;
                if ({1'b0, la_w} == NW - 8'd1) begin la_w <= 0; la_n <= la_n + 13'd1; end
            end
            if (ib) begin
                lb_w <= lb_w + 7'd1;
                if ({1'b0, lb_w} == NW - 8'd1) begin lb_w <= 0; lb_n <= lb_n + 13'd1; end
            end
        end
    end
    always @(posedge clk) begin
        wa_a <= {la_n[1:0], la_w}; wa_d <= fab ? xbr_q : d_q;
        wb_a <= {lb_n[1:0], lb_w}; wb_d <= fbb ? xbr_q : d_q;
    end

    // ------------------------------------------------------------------
    // stage 1: x = ADD(a, b) and its row sum
    // ------------------------------------------------------------------
    reg  [12:0] s3_done;                 // rows stage 3 has read
    reg         s1_run;
    reg  [ 6:0] s1_w;
    reg         of_ok;                   // room for the words in flight + more
    wire        s1_rows = (fa1 ? la_n != 0 : la_n != s1_done) &&
                          (fcp || (fb1 ? lb_n != 0 : lb_n != s1_done));
    reg         s1_ok;                   // registered: rows in, a buffer row free
    wire        s1_go = busy && (s1_run || s1_ok) && (!fcp || of_ok);
    wire        s1_end = ({1'b0, s1_w} == NW - 8'd1);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_run <= 1'b0; s1_w <= 0; s1_done <= 0; s1_ok <= 1'b0;
        end else if (start) begin
            s1_run <= 1'b0; s1_w <= 0; s1_done <= 0; s1_ok <= 1'b0;
        end else begin
            s1_ok <= p_ok && (s1_done != M) && s1_rows && !(s1_go && s1_end) && !s1_go &&
                     (fcp || (s1_done - s3_done) < 13'd4);
            if (s1_go) begin
                s1_run <= !s1_end;
                s1_w   <= s1_end ? 7'd0 : s1_w + 7'd1;
                if (s1_end) s1_done <= s1_done + 13'd1;
            end
        end
    end
    wire [31:0] ba_q, bb_q;
    npu_sdp_ram #(.DEPTH(512), .AW(9)) u_ba (.clk(clk), .we({4{wa_v}}), .waddr(wa_a), .wdata(wa_d),
        .raddr({fa1 ? 2'd0 : s1_done[1:0], s1_w}), .rdata(ba_q));
    npu_sdp_ram #(.DEPTH(512), .AW(9)) u_bb (.clk(clk), .we({4{wb_v}}), .waddr(wb_a), .wdata(wb_d),
        .raddr({fb1 ? 2'd0 : s1_done[1:0], s1_w}), .rdata(bb_q));

    // pipeline tags: v = word, e = last of the row, a = x buffer address
    localparam L1 = 6;                   // issue -> x registered
    reg  [L1:1] a_v, a_e;
    reg  [ 8:0] a_a [1:L1];
    integer i;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin a_v <= 0; a_e <= 0; end
        else begin a_v <= {a_v[L1-1:1], s1_go}; a_e <= {a_e[L1-1:1], s1_go && s1_end}; end
    always @(posedge clk) begin
        a_a[1] <= {s1_done[1:0], s1_w};
        for (i = 2; i <= L1; i = i + 1) a_a[i] <= a_a[i-1];
    end
    wire [31:0] x_w;                     // x at stage L1 (a itself in COPY)
    wire [31:0] add_x;
    reg  [31:0] cpd [2:L1];
    always @(posedge clk) begin
        cpd[2] <= ba_q;
        for (i = 3; i <= L1; i = i + 1) cpd[i] <= cpd[i-1];
    end
    assign x_w = add_x;
    genvar gl;
    generate for (gl = 0; gl < 4; gl = gl + 1) begin : g_s1
        npu_ln_add u_add (.clk(clk), .we(pw_s[3:0]), .wa(pw_a[3:0]), .wd(pw_d[26:0]),
                          .u(ba_q[8*gl +: 8]), .v(bb_q[8*gl +: 8]), .y(add_x[8*gl +: 8]));
    end endgenerate
    // row sum: 4 values, then the accumulator
    reg  signed [ 9:0] sx4;
    reg                sx_v, sx_e, sx_e2, sx_f;
    reg  signed [16:0] sx;
    always @(posedge clk) begin
        sx4 <= $signed(x_w[7:0]) + $signed(x_w[15:8]) + $signed(x_w[23:16]) + $signed(x_w[31:24]);
        if (sx_v) sx <= (sx_f ? 17'sd0 : sx) + sx4;
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin sx_v <= 1'b0; sx_e <= 1'b0; sx_e2 <= 1'b0; sx_f <= 1'b1; end
        else begin
            sx_v <= a_v[L1] && !fcp; sx_e <= a_e[L1] && !fcp; sx_e2 <= sx_e;
            if (start) sx_f <= 1'b1; else if (sx_v) sx_f <= sx_e;
        end

    // ------------------------------------------------------------------
    // threshold searches (a table RAM each) and per-row values
    // ------------------------------------------------------------------
    wire        m_v, r_v;
    wire [31:0] m_w0, m_w1, m_w2, m_w3, r_w3;
    wire [ 9:0] tm_a, tr_a;
    reg  [31:0] tm_q, tr_q;
    // simple dual-port RAMs with separate write and read addresses (see the
    // Rxs table below for why). The r search only uses words 256..511 (U) and
    // 768..1023 (Rrg), so its copy holds just those; its w0 and w2 are not used.
    (* ram_style = "block" *) reg [31:0] tram  [0:1023];
    (* ram_style = "block" *) reg [31:0] trram [0:511];
    wire        tw = pw_v && !pw_a[10];
    always @(posedge clk) begin
        if (tw) tram[pw_a[9:0]] <= pw_d;
        tm_q <= tram[tm_a];
    end
    always @(posedge clk) begin
        if (tw && pw_a[8]) trram[{pw_a[9], pw_a[7:0]}] <= pw_d;
        tr_q <= trram[{tr_a[9], tr_a[7:0]}];
    end
    wire signed [16:0] sq;
    wire               sq_e2;
    npu_ln_search #(.TB(2'd0)) u_sm (.clk(clk), .rst_n(rst_n), .go(sx_e2), .s(sx),
        .ta(tm_a), .tq(tm_q), .v(m_v), .w0(m_w0), .w1(m_w1), .w2(m_w2), .w3(m_w3));
    npu_ln_search #(.TB(2'd1)) u_sr (.clk(clk), .rst_n(rst_n), .go(sq_e2), .s(sq),
        .ta(tr_a), .tq(tr_q), .v(r_v), .w0(), .w1(), .w2(), .w3(r_w3));
    reg signed [21:0] row_rq [0:3];
    reg signed [40:0] row_kk [0:3];
    reg signed [24:0] row_ms [0:3];
    reg signed [24:0] row_rg [0:3];
    reg [12:0] m_n, r_n;                 // rows with m / with r
    // (row_kk one cycle after m_n moves on: stage 2 reads it 4 cycles later)
    reg        kk_v;
    reg [ 1:0] kk_a;
    reg [21:0] kk_q;
    always @(posedge clk) begin
        kk_v <= m_v; kk_a <= m_n[1:0]; kk_q <= {m_w3[31:25], m_w1[31:17]};
        if (m_v) begin
            row_rq[m_n[1:0]] <= {m_w2[31:25], m_w0[31:17]};
            row_ms[m_n[1:0]] <= m_w2[24:0];
        end
        if (kk_v) row_kk[kk_a] <= $signed({c_cq[31], c_cq, 8'd0}) + $signed({15'd0, kk_q, 4'd0});
        if (r_v) row_rg[r_n[1:0]] <= r_w3[24:0];
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin m_n <= 0; r_n <= 0; end
        else if (start) begin m_n <= 0; r_n <= 0; end
        else begin if (m_v) m_n <= m_n + 13'd1; if (r_v) r_n <= r_n + 13'd1; end

    // ------------------------------------------------------------------
    // stage 2: q = SQD(x, m) and its row sum
    // ------------------------------------------------------------------
    reg  [12:0] s2_done;
    reg  [ 6:0] s2_w;
    wire        s2_go  = busy && (m_n != s2_done);
    wire        s2_end = ({1'b0, s2_w} == NW - 8'd1);
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin s2_done <= 0; s2_w <= 0; end
        else if (start) begin s2_done <= 0; s2_w <= 0; end
        else if (s2_go) begin
            s2_w <= s2_end ? 7'd0 : s2_w + 7'd1;
            if (s2_end) s2_done <= s2_done + 13'd1;
        end
    wire [31:0] x2_q, x3_q;
    wire        xw_v = a_v[L1] && !fcp;
    reg  [12:0] s3_n;
    reg  [ 6:0] s3_w;
    npu_sdp_ram #(.DEPTH(512), .AW(9)) u_x2 (.clk(clk), .we({4{xw_v}}), .waddr(a_a[L1]), .wdata(x_w),
        .raddr({s2_done[1:0], s2_w}), .rdata(x2_q));
    npu_sdp_ram #(.DEPTH(512), .AW(9)) u_x3 (.clk(clk), .we({4{xw_v}}), .waddr(a_a[L1]), .wdata(x_w),
        .raddr({s3_n[1:0], s3_w}), .rdata(x3_q));
    localparam L2 = 8;                   // issue -> q registered
    reg  [L2:1] b_v, b_e;
    reg  [ 1:0] b_r [1:3];
    reg  [ 1:0] b_r4;
    reg  signed [21:0] rq3;
    reg  signed [40:0] kk5;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin b_v <= 0; b_e <= 0; end
        else begin b_v <= {b_v[L2-1:1], s2_go}; b_e <= {b_e[L2-1:1], s2_go && s2_end}; end
    always @(posedge clk) begin          // the row's Rq / Kq when the lanes need them
        b_r[1] <= s2_done[1:0]; b_r[2] <= b_r[1]; b_r[3] <= b_r[2];
        rq3 <= row_rq[b_r[2]];
        b_r4 <= b_r[3];
        kk5 <= row_kk[b_r4];
    end
    wire [31:0] q_w;
    generate for (gl = 0; gl < 4; gl = gl + 1) begin : g_s2
        npu_ln_sqd u_sqd (.clk(clk), .x(x2_q[8*gl +: 8]), .ox(c_ox), .mq(c_mq), .rq(rq3), .kk(kk5),
                          .q(q_w[8*gl +: 8]));
    end endgenerate
    reg  signed [ 9:0] sq4;
    reg                sq_v, sq_e, sq_e2r, sq_f;
    reg  signed [16:0] sqr;
    assign sq = sqr;
    assign sq_e2 = sq_e2r;
    always @(posedge clk) begin
        sq4 <= $signed(q_w[7:0]) + $signed(q_w[15:8]) + $signed(q_w[23:16]) + $signed(q_w[31:24]);
        if (sq_v) sqr <= (sq_f ? 17'sd0 : sqr) + sq4;
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin sq_v <= 1'b0; sq_e <= 1'b0; sq_e2r <= 1'b0; sq_f <= 1'b1; end
        else begin
            sq_v <= b_v[L2]; sq_e <= b_e[L2]; sq_e2r <= sq_e;
            if (start) sq_f <= 1'b1; else if (sq_v) sq_f <= sq_e;
        end

    // ------------------------------------------------------------------
    // stage 3: y
    // ------------------------------------------------------------------
    wire        s3_go  = busy && (r_n != s3_n) && of_ok;
    wire        s3_end = ({1'b0, s3_w} == NW - 8'd1);
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin s3_n <= 0; s3_w <= 0; s3_done <= 0; end
        else if (start) begin s3_n <= 0; s3_w <= 0; s3_done <= 0; end
        else begin
            s3_done <= s3_n;
            if (s3_go) begin
                s3_w <= s3_end ? 7'd0 : s3_w + 7'd1;
                if (s3_end) s3_n <= s3_n + 13'd1;
            end
        end
    (* ram_style = "block" *) reg [63:0] gbram [0:127];
    reg  [63:0] gb_q;                    // {beta, gamma}
    wire        gb_w0 = pw_v && (pw_a[10:7] == 4'd10);         // 1280..1407
    wire        gb_w1 = pw_v && (pw_a[10:7] == 4'd11);         // 1408..1535
    always @(posedge clk) begin
        if (gb_w0) gbram[pw_a[6:0]][31:0]  <= pw_d;
        if (gb_w1) gbram[pw_a[6:0]][63:32] <= pw_d;
        gb_q <= gbram[s3_w];
    end
    reg  signed [24:0] rrg1, rms1;
    always @(posedge clk) begin rrg1 <= row_rg[s3_n[1:0]]; rms1 <= row_ms[s3_n[1:0]]; end
    localparam L3 = 21;                  // issue -> y registered
    reg  [L3:1] c_v;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) c_v <= 0; else c_v <= {c_v[L3-1:1], s3_go};
    wire        rx_we = pw_v && (pw_a[10:8] == 3'd4);          // 1024..1279
    wire [31:0] y_w;
    generate for (gl = 0; gl < 2; gl = gl + 1) begin : g_s3
        // Rxs table, one simple dual-port copy per lane (a RAMB18 each). Do
        // not share one true dual-port RAM with a muxed read/write address:
        // Vivado 2024.1 dropped that mux and wrote every entry to the read
        // address (RTL simulation passes, the netlist and the board do not).
        wire [7:0] rx_a0, rx_a1;
        reg  [24:0] rx_q0, rx_q1;
        (* ram_style = "block" *) reg [24:0] rx0 [0:255];
        (* ram_style = "block" *) reg [24:0] rx1 [0:255];
        always @(posedge clk) begin
            if (rx_we) rx0[pw_a[7:0]] <= pw_d[24:0];
            rx_q0 <= rx0[rx_a0];
        end
        always @(posedge clk) begin
            if (rx_we) rx1[pw_a[7:0]] <= pw_d[24:0];
            rx_q1 <= rx1[rx_a1];
        end
        npu_ln_tail u_t0 (.clk(clk), .we(pw_s[11:4]), .wa(pw_a[3:0]), .wd(pw_d[26:0]),
            .og(c_og), .org(c_org), .ox(c_ox), .crgp(c_rgp), .crgn(c_rgn), .cmsp(c_msp), .cmsn(c_msn),
            .cxsp(c_xsp), .cxsn(c_xsn), .rrg(rrg1), .rms(rms1),
            .x(x3_q[16*gl +: 8]), .gam(gb_q[16*gl +: 8]), .bet(gb_q[32 + 16*gl +: 8]),
            .rx_a(rx_a0), .rx_q(rx_q0), .y(y_w[16*gl +: 8]));
        npu_ln_tail u_t1 (.clk(clk), .we(pw_s[11:4]), .wa(pw_a[3:0]), .wd(pw_d[26:0]),
            .og(c_og), .org(c_org), .ox(c_ox), .crgp(c_rgp), .crgn(c_rgn), .cmsp(c_msp), .cmsn(c_msn),
            .cxsp(c_xsp), .cxsn(c_xsn), .rrg(rrg1), .rms(rms1),
            .x(x3_q[16*gl + 8 +: 8]), .gam(gb_q[16*gl + 8 +: 8]), .bet(gb_q[32 + 16*gl + 8 +: 8]),
            .rx_a(rx_a1), .rx_q(rx_q1), .y(y_w[16*gl + 8 +: 8]));
    end endgenerate

    // ------------------------------------------------------------------
    // output: words of y (or a) into the FIFO and into the X banks
    // ------------------------------------------------------------------
    reg         o_v;
    reg  [31:0] o_d;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) o_v <= 1'b0; else o_v <= fcp ? a_v[L1] : c_v[L3];
    always @(posedge clk) o_d <= fcp ? cpd[L1] : y_w;
    (* ram_style = "distributed" *) reg [31:0] of [0:63];
    reg  [6:0] of_wp, of_rp, of_is;      // written, read, issued
    wire       w_go = fcp ? s1_go : s3_go;
    always @(posedge clk) if (o_v && !fnw) of[of_wp[5:0]] <= o_d;
    // one word per cycle out of the FIFO, two make a segment
    reg         sg_h;                    // low word held
    reg  [31:0] sg_l;
    reg  [ 6:0] y_w8;                    // word in the row
    reg  [31:0] y_p, y_row;
    wire        of_ne = (of_wp != of_rp);
    // a segment counts in seg_space from the cycle after seg_valid
    wire        sg_ok = (seg_space > {3'd0, seg_valid});
    wire        of_pop = of_ne && (!sg_h || sg_ok);
    wire [31:0] of_q = of[of_rp[5:0]];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            of_wp <= 0; of_rp <= 0; of_is <= 0; of_ok <= 1'b0; sg_h <= 1'b0; sg_l <= 0;
            seg_valid <= 1'b0; seg_addr <= 0; seg_data <= 0; y_w8 <= 0; y_p <= 0; y_row <= 0;
        end else if (start) begin
            of_wp <= 0; of_rp <= 0; of_is <= 0; of_ok <= 1'b1; sg_h <= 1'b0; seg_valid <= 1'b0;
            y_w8 <= 0; y_p <= cfg_y_addr; y_row <= cfg_y_addr;
        end else begin
            if (w_go && !fnw) of_is <= of_is + 7'd1;
            if (o_v && !fnw)  of_wp <= of_wp + 7'd1;
            of_ok <= (of_is - of_rp) < 7'd61;
            seg_valid <= 1'b0;
            if (of_pop) begin
                of_rp <= of_rp + 7'd1;
                sg_h  <= !sg_h;
                if (!sg_h) sg_l <= of_q;
                else begin
                    seg_valid <= 1'b1;
                    seg_addr  <= y_p;
                    seg_data  <= {of_q, sg_l};
                    y_p       <= y_p + 32'd8;
                end
                y_w8 <= y_w8 + 7'd1;
                if ({1'b0, y_w8} == NW - 8'd1) begin
                    y_w8  <= 0;
                    y_p   <= y_row + cfg_y_stride;
                    y_row <= y_row + cfg_y_stride;
                end
            end
        end
    end
    // X bank region B, and the count of finished rows
    reg  [ 6:0] ox_w;
    reg  [ 4:0] ox_r;
    reg  [ 2:0] ox_p;
    reg  [11:0] ox_b;
    reg  [12:0] ox_n;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xbo_v <= 1'b0; xbo_bank <= 0; xbo_wa <= 0; ox_w <= 0; ox_r <= 0; ox_b <= 0; ox_n <= 0;
            ox_p <= 0; xbo_w <= 0; xbo_p <= 0; xbo_r0 <= 1'b0; xbo_ref <= 1'b0;
        end else if (start) begin
            xbo_v <= 1'b0; ox_w <= 0; ox_r <= 0; ox_b <= 12'd3072; ox_n <= 0; ox_p <= 0;
        end else begin
            xbo_v    <= o_v && fxb;
            xbo_bank <= ox_r;
            xbo_wa   <= ox_b + {5'd0, ox_w};
            xbo_w <= ox_w; xbo_p <= ox_p; xbo_r0 <= (ox_r == 5'd0); xbo_ref <= frf;
            if (o_v) begin
                ox_w <= ox_w + 7'd1;
                if ({1'b0, ox_w} == NW - 8'd1) begin
                    ox_w <= 0;
                    ox_n <= ox_n + 13'd1;
                    if (ox_r == 5'd24) begin ox_r <= 0; ox_b <= ox_b + {4'd0, NW}; ox_p <= ox_p + 3'd1; end
                    else ox_r <= ox_r + 5'd1;
                end
            end
        end
    end
    always @(posedge clk) xbo_wd <= o_d;

    // ------------------------------------------------------------------
    // op control
    // ------------------------------------------------------------------
    reg [2:0] fin;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0; done <= 1'b0; fin <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy <= 1'b1; fin <= 0;
            end else if (busy) begin
                if (ox_n == M && of_wp == of_rp && !o_v && !xbo_v && !seg_valid && !rq_valid &&
                    wr_idle && rd_idle) begin
                    fin <= fin + 3'd1;
                    if (fin == 3'd4) begin busy <= 1'b0; done <= 1'b1; end
                end else begin
                    fin <= 0;
                end
            end
        end
    end
endmodule

// -----------------------------------------------------------------------------
// clamp8((T0[u>>4] + T1[u&15] + T2[v>>4] + T3[v&15]) >> 18); u, v at t, y
// registered at the end of t+4 (5 registers)
// -----------------------------------------------------------------------------
module npu_ln_add (
    input             clk,
    input      [ 3:0] we,
    input      [ 3:0] wa,
    input      [26:0] wd,
    input      [ 7:0] u,
    input      [ 7:0] v,
    output reg [ 7:0] y
);
    (* ram_style = "distributed" *) reg [26:0] t0 [0:15];
    (* ram_style = "distributed" *) reg [26:0] t1 [0:15];
    (* ram_style = "distributed" *) reg [26:0] t2 [0:15];
    (* ram_style = "distributed" *) reg [26:0] t3 [0:15];
    always @(posedge clk) begin
        if (we[0]) t0[wa] <= wd;
        if (we[1]) t1[wa] <= wd;
        if (we[2]) t2[wa] <= wd;
        if (we[3]) t3[wa] <= wd;
    end
    reg        [ 7:0] u1, v1;
    reg signed [26:0] q0, q1, q2, q3;
    reg signed [27:0] s0, s1;
    reg signed [28:0] s;
    wire signed [10:0] h = s[28:18];
    always @(posedge clk) begin
        u1 <= u; v1 <= v;
        q0 <= t0[u1[7:4]]; q1 <= t1[u1[3:0]]; q2 <= t2[v1[7:4]]; q3 <= t3[v1[3:0]];
        s0 <= q0 + q1; s1 <= q2 + q3;
        s  <= s0 + s1;
        y  <= (h > 11'sd127) ? 8'h7F : (h < -11'sd128) ? 8'h80 : h[7:0];
    end
endmodule

// -----------------------------------------------------------------------------
// q = clamp8((mq * X^2 + 32 * rq * X + kk) >> 30), X = x + ox. x at t, rq at
// t+2, kk at t+4; q registered at the end of t+6 (7 registers). 2 DSPs.
// -----------------------------------------------------------------------------
module npu_ln_sqd (
    input                    clk,
    input             [ 7:0] x,
    input      signed [ 8:0] ox,
    input             [23:0] mq,
    input      signed [21:0] rq,
    input      signed [40:0] kk,
    output reg        [ 7:0] q
);
    reg signed [ 9:0] xo, xo1;
    reg        [ 8:0] xm;
    (* use_dsp = "no" *) reg [17:0] xx;
    reg signed [17:0] xa, xb;
    reg signed [14:0] xs;
    reg signed [24:0] ma, mb;
    reg signed [21:0] ra;
    reg signed [36:0] m2;
    reg signed [42:0] m1;
    reg signed [43:0] p2, p1;
    wire signed [13:0] h = p1[43:30];
    wire signed [ 9:0] xo_c = $signed(x) + ox;
    always @(posedge clk) begin
        xo  <= xo_c;                                     // t
        xm  <= xo_c[9] ? -xo_c[8:0] : xo_c[8:0];
        xx  <= xm * xm;                                  // t+1
        xo1 <= xo;
        xa  <= xx;                                       // t+2
        ma  <= {1'b0, mq};
        xs  <= {xo1, 5'd0};
        ra  <= rq;
        xb  <= xa;                                       // t+3
        mb  <= ma;
        m2  <= ra * xs;
        m1  <= mb * xb;                                  // t+4
        p2  <= m2 + kk;
        p1  <= m1 + p2;                                  // t+5
        q   <= (h > 14'sd127) ? 8'h7F : (h < -14'sd128) ? 8'h80 : h[7:0];   // t+6
    end
endmodule

// -----------------------------------------------------------------------------
// 8-step search: pos = #{k : T[k] <= s} for the sorted table TB (17-bit
// signed values), then w0 .. w3 = entry pos of the four tables. 48 cycles.
// -----------------------------------------------------------------------------
module npu_ln_search #(
    parameter [1:0] TB = 2'd0
) (
    input                    clk,
    input                    rst_n,
    input                    go,
    input      signed [16:0] s,
    output reg        [ 9:0] ta,
    input             [31:0] tq,
    output reg               v,
    output reg        [31:0] w0,
    output reg        [31:0] w1,
    output reg        [31:0] w2,
    output reg        [31:0] w3
);
    reg         run;
    reg  [ 3:0] st;                    // 0..7 search bit 7..0, 8..11 tables 0..3
    reg  [ 1:0] ph;
    reg  [ 7:0] pos;
    reg signed [16:0] sv;
    reg  [31:0] tw;
    wire signed [16:0] tv = tw[16:0];
    wire [ 7:0] bitm = 8'h80 >> st[2:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 1'b0; st <= 0; ph <= 0; v <= 1'b0;
        end else begin
            v <= 1'b0;
            if (go) begin run <= 1'b1; st <= 0; ph <= 0; end
            else if (run) begin
                ph <= ph + 2'd1;
                if (ph == 2'd3) begin
                    st <= st + 4'd1;
                    if (st == 4'd11) begin run <= 1'b0; v <= 1'b1; end
                end
            end
        end
    end
    always @(posedge clk) begin
        // ph 0: address; 1: RAM read; 2: data registered; 3: used
        ta <= st[3] ? {st[1:0], pos} : {TB, pos | (bitm - 8'd1)};
        tw <= tq;
        if (go) begin
            sv <= s; pos <= 8'd0;
        end else if (run && ph == 2'd3) begin
            if (!st[3]) begin if (tv <= sv) pos <= pos | bitm; end
            else case (st[1:0])
                2'd0: w0 <= tw;
                2'd1: w1 <= tw;
                2'd2: w2 <= tw;
                default: w3 <= tw;
            endcase
        end
    end
endmodule

// -----------------------------------------------------------------------------
// one lane of stage 3: rg = r * gamma, ms = m * rg, xs = x * rg,
// t = beta - ms, y = xs + t. x, gam, bet, rrg, rms at t (after the RAM read);
// y registered at the end of t+19 (20 registers). 3 DSPs.
// -----------------------------------------------------------------------------
module npu_ln_tail (
    input                    clk,
    input             [ 7:0] we,
    input             [ 3:0] wa,
    input             [26:0] wd,
    input      signed [ 8:0] og, org, ox,
    input      signed [24:0] crgp, crgn, cmsp, cmsn, cxsp, cxsn,
    input      signed [24:0] rrg, rms,
    input             [ 7:0] x, gam, bet,
    output            [ 7:0] rx_a,
    input             [24:0] rx_q,
    output            [ 7:0] y
);
    // rg: operands t, product registers t+1.. (npu_ln_mul: 5 registers)
    reg signed [ 9:0] g1;
    reg signed [24:0] rr1, rm1;
    always @(posedge clk) begin g1 <= $signed(gam) + og; rr1 <= rrg; rm1 <= rms; end   // t
    wire [7:0] rg;                                                                     // after t+4
    npu_ln_mul #(.S(23)) u_rg (.clk(clk), .r(rr1), .b(g1), .cp(crgp), .cn(crgn), .y(rg));
    // delays: rms to t+5, x to t+5, beta to t+10
    reg [24:0] rmd [0:3];
    reg [ 7:0] xd  [0:5];
    reg [ 7:0] bd  [0:9];
    integer i;
    always @(posedge clk) begin
        rmd[0] <= rm1; for (i = 1; i < 4; i = i + 1) rmd[i] <= rmd[i-1];
        xd[0]  <= x;   for (i = 1; i < 6; i = i + 1) xd[i]  <= xd[i-1];
        bd[0]  <= bet; for (i = 1; i < 10; i = i + 1) bd[i] <= bd[i-1];
    end
    // t+5: rg' and the Rxs lookup (the RAM's register is t+5 too)
    assign rx_a = {!rg[7], rg[6:0]};
    reg signed [ 9:0] rg1, x1;
    reg signed [24:0] rm6;
    reg signed [ 9:0] rg0;
    always @(posedge clk) begin
        rg0 <= $signed(rg) + org;              // t+5
        rm6 <= rmd[3];
        x1  <= $signed(xd[4]) + ox;
    end
    wire [7:0] ms, xs;                                                                 // after t+9
    npu_ln_mul #(.S(23)) u_ms (.clk(clk), .r(rm6), .b(rg0), .cp(cmsp), .cn(cmsn), .y(ms));
    npu_ln_mul #(.S(19)) u_xs (.clk(clk), .r($signed(rx_q)), .b(x1), .cp(cxsp), .cn(cxsn), .y(xs));
    // t = beta - ms: t+10 .. t+14
    wire [7:0] t;
    npu_ln_add u_sub (.clk(clk), .we(we[3:0]), .wa(wa), .wd(wd), .u(bd[9]), .v(ms), .y(t));
    reg [7:0] xsd [0:4];
    always @(posedge clk) begin
        xsd[0] <= xs; for (i = 1; i < 5; i = i + 1) xsd[i] <= xsd[i-1];
    end
    // y = xs + t: 5 more registers
    npu_ln_add u_y (.clk(clk), .we(we[7:4]), .wa(wa), .wd(wd), .u(xsd[4]), .v(t), .y(y));
endmodule

// -----------------------------------------------------------------------------
// clamp8((r * b + (product < 0 ? cn : cp) * 256) >> S): r, b at t, y registered
// at the end of t+3 (4 registers). One DSP: A, B, M, P registers, C port.
// -----------------------------------------------------------------------------
module npu_ln_mul #(parameter S = 23) (
    input                    clk,
    input      signed [24:0] r,
    input      signed [ 9:0] b,
    input      signed [24:0] cp, cn,
    output reg        [ 7:0] y
);
    reg signed [24:0] ra;
    reg signed [ 9:0] ba;
    reg signed [34:0] m;
    reg signed [32:0] c;
    reg signed [35:0] p;
    wire signed [35-S:0] h = p[35:S];
    always @(posedge clk) begin
        ra <= r; ba <= b;
        m  <= ra * ba;
        c  <= {(ra[24] ^ ba[9]) ? cn : cp, 8'd0};
        p  <= m + c;
        y  <= (h > 127) ? 8'h7F : (h < -128) ? 8'h80 : h[7:0];
    end
endmodule

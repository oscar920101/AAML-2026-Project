`timescale 1ns / 1ps
// =============================================================================
// npu_sparse.v -- which columns of the GEMM's X are not all "zero"
//
// While FFN 1 writes its output into X bank region A (Y_XBANK), this module
// notes for every column k and every pass p (25 rows) whether any row of the
// pass has a value other than the output zero point (nonzero after FFN 2 adds
// its input offset). FFN 2 (SPARSE, flags[6]) then
//   * loads only the W columns used by at least one pass (run list), and
//   * issues only the k used by the pass being computed (scanner).
// A skipped k would add 0 * w to every accumulator, so Y is the same.
//
// The LayerNorm engine's output (X bank region B) gets such a mask too, against
// a reference row: bit = some row of the pass differs from ref[k]. The GEMM on
// it (REF, flags[13]) multiplies x - ref[k], and only issues the k of the
// mask; W is loaded whole. That GEMM may be an FFN 1, which builds the mask
// of its own Y meanwhile, so this one lives where p would be 5..7 (rf_addr).
//
// mask  : 1024 x 16, address {w, p}, bit b = column 16w + b (one RAMB18)
// runs  : 1024 x 18, {start[10:0], len - 1 [6:0]} over the union of the
//         passes, runs at most 128 columns long, in increasing order. Holes
//         of up to cfg_gap columns inside a run are loaded too (cheaper than
//         another DDR burst).
// =============================================================================
module npu_sparse (
    input             clk,
    input             rst_n,
    // build side: one word (4 columns) of FFN 1's output per nz_v, in the
    // order group, pass, row, word
    input             b_start,      // a Y_XBANK GEMM starts
    input             nz_v,
    input      [ 6:0] nz_g,         // 16-column group
    input      [ 1:0] nz_w,         // word in the group
    input      [ 2:0] nz_p,         // pass
    input             nz_r0,        // first row of the pass
    input             nz_rl,        // last row of the matrix (t == M - 1)
    input             nz_gl,        // last group
    input      [ 3:0] nz_b,         // column value != zero point
    input      [ 3:0] cfg_gap,
    output            b_busy,       // run list not finished
    // LayerNorm side: words of a row in order, 4 columns each (N <= 512)
    input             r_v,
    input      [ 6:0] r_w,          // word in the row
    input      [ 2:0] r_p,          // pass
    input             r_r0,         // first row of the pass
    input      [ 3:0] r_b,          // column value != reference
    // run list read (rl_q one cycle after rl_ra)
    input      [ 9:0] rl_ra,
    output reg [17:0] rl_q,
    output reg [10:0] rl_n,
    // scanner: stream of used k, pass 0 .. np-1, over and over
    input             s_start,
    input      [ 7:0] s_nw,         // mask words per pass (ceil(K / 16))
    input      [ 2:0] s_np,
    input             s_ref,        // scan the LayerNorm's mask
    output reg        k_v,
    output reg [10:0] k_k,
    output reg        k_first,      // first / last k of the pass
    output reg        k_last,
    input             k_take
);
    // ------------------------------------------------------------------
    // mask: the OR of a tile's rows so far is written with every word, so
    // the tile's last write leaves the final value
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [15:0] mram [0:1023];
    reg  [15:0] acc, uni;
    wire [15:0] nz16    = {12'd0, nz_b} << {nz_w, 2'b00};
    wire        tile0   = nz_r0 && (nz_w == 2'd0);
    wire [15:0] acc_n   = (tile0 ? 16'd0 : acc) | nz16;
    wire [15:0] uni_n   = ((tile0 && nz_p == 3'd0) ? 16'd0 : uni) | nz16;
    reg         mw_v;
    reg  [ 9:0] mw_a;
    reg         ex_push, ex_pl;     // a group's union is complete
    reg  [ 6:0] ex_pg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc <= 0; uni <= 0; mw_v <= 1'b0; mw_a <= 0; ex_push <= 1'b0; ex_pl <= 1'b0; ex_pg <= 0;
        end else begin
            mw_v    <= nz_v;
            ex_push <= nz_v && nz_rl && (nz_w == 2'd3);
            if (nz_v) begin
                acc   <= acc_n;
                uni   <= uni_n;
                mw_a  <= {nz_g, nz_p};
                ex_pl <= nz_gl;
                ex_pg <= nz_g;
            end
        end
    end
    // LayerNorm side: rows come one after the other, so each 16-column word is
    // read, ORed with the row's bits and written back
    function [9:0] rf_addr;         // word g, pass p (0..4)
        input [4:0] g;
        input [2:0] p;
        rf_addr = (p < 3'd3) ? {2'b00, g, p + 3'd5} : {2'b01, g, p + 3'd2};
    endfunction
    reg         ra_rd, rw_v;
    reg  [15:0] ra_acc, ra_old, rw_d;
    reg  [ 9:0] rw_a;
    reg  [15:0] m_q;
    wire [15:0] ra_nz  = {12'd0, r_b} << {r_w[1:0], 2'b00};
    wire [15:0] ra_new = ((r_w[1:0] == 2'd0) ? 16'd0 : ra_acc) | ra_nz;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin ra_rd <= 1'b0; rw_v <= 1'b0; end
        else begin ra_rd <= r_v && (r_w[1:0] == 2'd0); rw_v <= r_v && (r_w[1:0] == 2'd3); end
    always @(posedge clk) begin
        if (ra_rd) ra_old <= m_q;
        if (r_v) ra_acc <= ra_new;
        rw_a <= rf_addr(r_w[6:2], r_p);
        rw_d <= ra_new | (r_r0 ? 16'd0 : ra_old);
    end
    wire        mm_v = mw_v || rw_v;
    wire [ 9:0] mm_a = rw_v ? rw_a : mw_a;
    wire [15:0] mm_d = rw_v ? rw_d : acc;
    always @(posedge clk) if (mm_v) mram[mm_a] <= mm_d;

    // ------------------------------------------------------------------
    // run list: one column per cycle (a group takes FFN 1 at least 25)
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [17:0] rram [0:1023];
    reg        ex_on, ex_l, ex_end;
    reg [15:0] ex_b;
    reg [10:0] ex_k;
    reg        rn_v;                // open run rn_s .. rn_e
    reg [10:0] rn_s, rn_e;
    wire [10:0] ex_len  = ex_k - rn_s;
    wire [10:0] ex_gap  = ex_k - rn_e;            // zeros so far + 1
    wire        cl_len  = rn_v && ex_on &&  ex_b[0] && (ex_len >= 11'd128);
    wire        cl_gap  = rn_v && ex_on && !ex_b[0] && (ex_gap > {7'd0, cfg_gap});
    wire        rl_we   = cl_len || cl_gap || (ex_end && rn_v);
    wire [10:0] rn_len1 = rn_e - rn_s;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ex_on <= 1'b0; ex_l <= 1'b0; ex_end <= 1'b0; ex_b <= 0; ex_k <= 0;
            rn_v <= 1'b0; rn_s <= 0; rn_e <= 0; rl_n <= 0;
        end else if (b_start) begin
            ex_on <= 1'b0; ex_end <= 1'b0; rn_v <= 1'b0; rl_n <= 0;
        end else begin
            ex_end <= 1'b0;
            if (rl_we) rl_n <= rl_n + 11'd1;
            if (ex_push) begin
                ex_on <= 1'b1;
                ex_l  <= ex_pl;
                ex_b  <= uni;
                ex_k  <= {ex_pg, 4'd0};
            end else if (ex_on) begin
                ex_b <= {1'b0, ex_b[15:1]};
                ex_k <= ex_k + 11'd1;
                if (ex_k[3:0] == 4'd15) begin
                    ex_on  <= 1'b0;
                    ex_end <= ex_l;
                end
            end
            if (ex_on && ex_b[0]) begin
                rn_v <= 1'b1;
                rn_e <= ex_k;
                if (!rn_v || cl_len) rn_s <= ex_k;
            end else if (cl_gap || ex_end) begin
                rn_v <= 1'b0;
            end
        end
    end
    always @(posedge clk) begin
        if (rl_we) rram[rl_n[9:0]] <= {rn_s, rn_len1[6:0]};
        rl_q <= rram[rl_ra];
    end
    assign b_busy = mw_v || ex_push || ex_on || ex_end;

    // ------------------------------------------------------------------
    // scanner: mask words of pass p in order, the nonempty ones into a FIFO.
    // The last nonempty word of a pass is marked, so a word waits in pd_*
    // until the next one (or the end of the pass) is seen. A pass without
    // any used column gives k = 0 (its X is zero in every row of the pass).
    // ------------------------------------------------------------------
    reg         sc_on, s1_v, s1_end;
    reg  [ 6:0] sc_w, s1_w;
    reg  [ 2:0] sc_p;
    reg         sc_ref;
    (* ram_style = "distributed" *) reg [23:0] wf [0:15];   // {last, w, bits}
    reg  [ 4:0] wf_wp, wf_rp;
    reg         wf_room;
    wire        sc_go  = sc_on && wf_room;
    wire        sc_end = ({1'b0, sc_w} == s_nw - 8'd1);
    wire [ 9:0] m_ra   = r_v    ? rf_addr(r_w[6:2], r_p) :
                         sc_ref ? rf_addr(sc_w[4:0], sc_p) : {sc_w, sc_p};
    always @(posedge clk) m_q <= mram[m_ra];

    reg         pd_v, pd_fin;
    reg  [ 6:0] pd_w;
    reg  [15:0] pd_b;
    wire        s1_ne  = |m_q;
    wire        pd_wt  = pd_v && !pd_fin;                    // may still get 'last'
    wire        pd_out = pd_v && (pd_fin || (s1_v && (s1_ne || s1_end)));
    wire        pd_ol  = pd_fin || !s1_ne;
    always @(posedge clk) if (pd_out) wf[wf_wp[3:0]] <= {pd_ol, pd_w, pd_b};

    // current word -> one k per cycle, registered in k_*
    reg         cu_v, cu_l, cu_f;
    reg  [ 6:0] cu_w;
    reg  [15:0] cu_b;
    wire [15:0] cu_rest = cu_b & (cu_b - 16'd1);
    wire        cu_one  = (cu_rest == 16'd0);
    wire [15:0] cu_low  = cu_b & ~cu_rest;                   // lowest set bit
    wire [ 3:0] cu_i    = {|(cu_low & 16'hFF00), |(cu_low & 16'hF0F0),
                           |(cu_low & 16'hCCCC), |(cu_low & 16'hAAAA)};
    wire        k_adv   = cu_v && (!k_v || k_take);
    wire        wf_ne   = (wf_wp != wf_rp);
    wire        cu_load = wf_ne && (!cu_v || (k_adv && cu_one));
    wire [23:0] wf_q    = wf[wf_rp[3:0]];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sc_on <= 1'b0; s1_v <= 1'b0; s1_end <= 1'b0; sc_w <= 0; s1_w <= 0; sc_p <= 0; sc_ref <= 1'b0;
            wf_wp <= 0; wf_rp <= 0; wf_room <= 1'b0;
            pd_v <= 1'b0; pd_fin <= 1'b0; pd_w <= 0; pd_b <= 0;
            cu_v <= 1'b0; cu_l <= 1'b0; cu_f <= 1'b0; cu_w <= 0; cu_b <= 0;
            k_v <= 1'b0; k_k <= 0; k_first <= 1'b0; k_last <= 1'b0;
        end else if (s_start || b_start) begin
            sc_on <= s_start; s1_v <= 1'b0; sc_w <= 0; sc_p <= 0; sc_ref <= s_ref;
            wf_wp <= 0; wf_rp <= 0; wf_room <= 1'b1;
            pd_v <= 1'b0; pd_fin <= 1'b0; cu_v <= 1'b0; cu_f <= 1'b1; k_v <= 1'b0;
        end else begin
            // up to 3 more words arrive after wf_room falls
            wf_room <= (wf_wp - wf_rp) < 5'd11;
            s1_v    <= sc_go;
            s1_end  <= sc_end;
            s1_w    <= sc_w;
            if (sc_go) begin
                if (sc_end) begin
                    sc_w <= 0;
                    sc_p <= (sc_p == s_np - 3'd1) ? 3'd0 : sc_p + 3'd1;
                end else begin
                    sc_w <= sc_w + 7'd1;
                end
            end
            if (pd_out) wf_wp <= wf_wp + 5'd1;
            if (s1_v && s1_ne) begin
                pd_v <= 1'b1; pd_fin <= s1_end; pd_w <= s1_w; pd_b <= m_q;
            end else if (s1_v && s1_end && !pd_wt) begin
                pd_v <= 1'b1; pd_fin <= 1'b1;   pd_w <= 7'd0; pd_b <= 16'd1;
            end else if (pd_out) begin
                pd_v <= 1'b0; pd_fin <= 1'b0;
            end
            // current word
            if (k_adv) begin
                cu_f <= cu_one && cu_l;
                cu_b <= cu_rest;
                if (cu_one) cu_v <= 1'b0;
            end
            if (cu_load) begin
                {cu_l, cu_w, cu_b} <= wf_q;
                cu_v  <= 1'b1;
                wf_rp <= wf_rp + 5'd1;
            end
            // k register
            if (k_adv) begin
                k_v     <= 1'b1;
                k_k     <= {cu_w, cu_i};
                k_first <= cu_f;
                k_last  <= cu_l && cu_one;
            end else if (k_take) begin
                k_v <= 1'b0;
            end
        end
    end
endmodule

`timescale 1ns / 1ps
// =============================================================================
// npu_ewise.v -- int8 elementwise engine (ADD / SUB / MUL / SQUARED_DIFFERENCE)
//
// Output is [rows][cols]; Y[r*ys + c] for r < M, c < N (N <= 512: the row
// buffers hold 128 words per row slot; the driver checks NPU_EW_MAX_COLS).
//   a = A[r*as + (bcastA ? 0 : c)],  b = B[r*bs + (bcastB ? 0 : c)]
//   LA, LB : 256-entry int32 tables loaded from LUT_ADDR (LA = words 0..255,
//            LB = words 256..511), indexed by the raw int8 value (as uint8)
//   mode 0 (ADD): v = LA[a] + LB[b]            (SUB: software negates LB)
//   mode 1 (MUL): v = LA[a] * LB[b]            (LA/LB must fit in 18 bits)
//   mode 2 (SQD): d = LA[a] + LB[b]; v = d * d (d must fit in 18 bits)
//   Y = clamp(MBQM(v, mult, shift) + zp, act_min, act_max)
// B row table (flags[5], M <= 256): row r of B starts at T[r] instead of
//   B + r*bs, where T = cfg_btab_addr holds M 32-bit addresses. It is read
//   before the first row, so several output rows can share one B row.
// Row sums (flags[6]): the int32 sum of each output row's int8 values is
//   written to S + 4r (S = cfg_sum_addr), one cycle after the row's last data
//   segment. With Y also written, rows need N >= 5 so that cycle is free.
// No Y (flags[7]): the output values are not written (row sums only).
// Row stride 0 (A, or B without the row table): every output row reads the
//   same input row, so it is requested once and kept in buffer slot 0.
// B row table: a row whose table entry equals the previous row's is not
//   requested again; it uses the buffer slot of that load.
// Fused LayerNorm mode (flags[8]; mode ADD, no B row table, N >= 5): per row
//   x = ADD(a, b) as above, written to Y and kept on chip; s = sum of the row
//   of x; m = T-count(s) - 128 with T = 256 int32 thresholds (LUT words
//   1024..1279, non-decreasing, T[k] = least s whose MEAN output is
//   >= k - 127, T[255] = INT32_MAX), found by binary search;
//   q = clamp(MBQM((LA2[x] + LB2[m])^2, mult2, shift2) + zp2, min2, max2)
//   with LA2 = LUT words 512..767, LB2 = 768..1023; and S[r] =
//   {m, sum of the row of q (24-bit signed)}. The SQD row r - 1 is issued
//   interleaved quad by quad with ADD row r (alternating when both are ready),
//   so the writes of x are spread over both.
// Chain mode (flags[9]; B row table, M <= 256): per row, xs = the op of mode
//   (A x B row) with the first requant set, kept on chip only; then
//   y = clamp(MBQM(LA2[xs] + LB2[c], mult2, shift2) + zp2, min2, max2), c the
//   row's C row, written to Y. The table holds 2M addresses: M B rows, then
//   M C rows (C row r at T[M + r]). LUT = LA, LB, LA2, LB2 (1024 words).
//   Like the fused mode, the second step of row r - 1 is interleaved with
//   the first step of row r.
//   C once (flags[10], chain mode): every row's C row is the C row of row 0
//   (T[M]); it is requested once and kept in C buffer slot 0.
//   X bank write (flags[11], chain mode): every output word of y also goes
//   to the GEMM X banks in the GEMM's own layout (row r in bank r % 25, slot
//   r / 25 at (r / 25) * NW, word i of the row at +i), so a following GEMM
//   with K = N and M = rows can use X_KEEP. Y is still written as usual. The
//   driver uses it only with N % 8 == 0, N <= 512 and rows <= 125.
//   X_BANK_B (flags[12], with flags[11]): to region B of the X banks (from
//   word 3072, read by a GEMM with X_REGB) instead of region A (from word 0).
// LN_DEDUP (flags[13], with the fused mode, M <= 256): also the row dedup
//   of the LayerNorm tail (layer_norm.cc). For each row in order, r =
//   Vr[#{k : U[k] <= s}] with s = the row's SQD sum, U = LUT words
//   1280..1535 (int32) and Vr = the 256 bytes of words 1536..1599; the
//   key (m, r) gets a pair index pi and r an r index ri, both numbered in
//   order of first appearance. After the last row, the D block at D =
//   cfg_btab_addr (8-byte aligned) is written, every byte of it
//   (Wp = (3M + 2) & ~1 words, Mp = (M + 7) & ~7):
//     words [0, M): A + ri(i) * N; [M, 2M): B + pi(i) * N; [2M, Wp): for
//     p < k2, A + ri(first row of pair p) * N, else beta;
//     then bytes ur[0, Mp) (the r of index j, 0 for j >= k1), um[0, Mp) (the
//     m of pair j, 0 for j >= k2), and u32 k1, u32 k2.
//   A = cfg_dd_a, B = cfg_dd_b, beta = cfg_dd_beta. SQD row r only starts
//   when row r - 4 has been through the dedup (4-entry row FIFO).
// Throughput: 4 elements / cycle (one buffer word of A and B, four LUT and
//   requant lanes) when the memory keeps up.
// =============================================================================
module npu_ewise (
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
    input      [31:0] cfg_lut_addr,
    input      [31:0] cfg_flags,     // [0] bcastA [1] bcastB [3:2] mode [4] keep LUT [5] B row table
                                     // [6] row sums [7] no Y [8] fused LayerNorm
                                     // [9] chain [10] C once [11] X bank write
                                     // [12] X bank region B [13] LN dedup
    input      [31:0] cfg_btab_addr,
    input      [31:0] cfg_sum_addr,
    input      [31:0] cfg_m,
    input      [31:0] cfg_n,
    input      [31:0] cfg_mult,
    input      [31:0] cfg_shift,
    input      [31:0] cfg_zp,
    input      [31:0] cfg_act_min,
    input      [31:0] cfg_act_max,
    input      [31:0] cfg_mult2,
    input      [31:0] cfg_shift2,
    input      [31:0] cfg_zp2,
    input      [31:0] cfg_act_min2,
    input      [31:0] cfg_act_max2,
    input      [31:0] cfg_dd_a,      // LN_DEDUP: base of the rg rows
    input      [31:0] cfg_dd_b,      // LN_DEDUP: base of the t rows
    input      [31:0] cfg_dd_beta,   // LN_DEDUP: address of the beta row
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
    output reg [ 3:0] seg_nbytes,
    output reg [63:0] seg_data,
    input      [ 3:0] seg_space,
    input             wr_idle,
    // GEMM X bank write (flags[11]); the GEMM is idle while EWISE runs
    output reg        xbo_v,
    output reg [ 4:0] xbo_bank,
    output reg [11:0] xbo_wa,
    output reg [31:0] xbo_wd
);
    // TAG_T is also ROWOP's tag; each engine only takes read data while busy
    localparam TAG_L = 3'd4, TAG_A = 3'd5, TAG_B = 3'd6, TAG_T = 3'd7;

    reg        busy;
    reg        bca, bcb, keep_lut, btab;
    reg        rsum, noy;  // row sums, no Y
    reg        a_once, b_once;  // stride-0 input: one row, loaded once
    reg        c_once;          // chain mode: one C row for all rows (flags[10])
    reg        lnf;             // fused LayerNorm mode
    reg        lnc;             // chain mode
    reg        lnd;             // LN dedup (flags[13], with the fused mode)
    reg        xbw;             // chain mode: y also into the GEMM X banks (flags[11])
    reg [ 5:0] ls2, rs2;        // its SQD requant shifts
    reg [ 1:0] mode;
    reg [11:0] M;          // rows (up to 4095)
    reg [11:0] N;          // cols (1..512)
    reg [ 9:0] NW;         // words per full row = ceil(N/4)
    reg [ 5:0] ls, rs;

    // ------------------------------------------------------------------
    // request generator
    // ------------------------------------------------------------------
    // B row table: loaded (tag T) before the first row request
    // Chain mode: the C row table follows (entries M .. 2M-1), and TAG_T data
    // after the tables are C rows.
    (* ram_style = "distributed" *) reg [31:0] btab_ram [0:255];
    (* ram_style = "distributed" *) reg [31:0] ctab_ram [0:255];
    reg  [8:0] lt_i;
    reg        tab_ready;
    wire       tab_we = rd_valid && rd_tag == TAG_T && busy && !tab_ready;
    wire       lt_hi  = {3'd0, lt_i} >= {1'b0, M};           // C table entry
    wire [8:0] lt_c   = lt_i - M[8:0];
    always @(posedge clk) if (tab_we && !lt_hi) btab_ram[lt_i[7:0]] <= rd_data;
    always @(posedge clk) if (tab_we && lt_hi) ctab_ram[lt_c[7:0]] <= rd_data;

    localparam RQ_IDLE = 3'd0, RQ_LUT = 3'd1, RQ_ROWS = 3'd2, RQ_DONE = 3'd3,
               RQ_TAB = 3'd4, RQ_TABW = 3'd5;
    reg [ 2:0] rqs;
    reg [11:0] rq_row;
    reg [ 1:0] rq_half;      // next request of the row: 0 A, 1 B, 2 C (chain mode)
    reg [31:0] rq_pa, rq_pb;
    reg [11:0] rows_done;    // rows fully consumed by the compute stage
    wire       rq_fire = rq_valid && rq_ready;
    // B row table: loads issued so far, the previous entry, and per row (in
    // order, at most 2 rows ahead of the compute stage) the load it uses
    reg [11:0] bl_cnt;
    reg [31:0] b_prev;
    reg [11:0] bq [0:3];
    reg [ 1:0] bq_wp, bq_rp;
    reg [ 2:0] bq_n;
    wire [31:0] b_entry = btab_ram[rq_row[7:0]];
    wire        b_reuse = btab && (rq_row != 12'd0) && (b_entry == b_prev);
    wire        bq_push = !start && (rqs == RQ_ROWS) && (!rq_valid || rq_fire) && (rq_row != M) &&
                          (rq_row < rows_done + 12'd2) && (rq_half == 2'd1) && btab;
    wire        bq_pop;            // compute stage: a table-mode row is done

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rqs <= RQ_IDLE; rq_valid <= 1'b0; rq_addr <= 0; rq_len <= 0; rq_tag <= 0;
            rq_row <= 0; rq_half <= 0; rq_pa <= 0; rq_pb <= 0;
            bl_cnt <= 0; b_prev <= 0;
        end else begin
            if (rq_fire) rq_valid <= 1'b0;
            if (start) begin
                rq_row <= 0; rq_half <= 0;
                rq_pa <= cfg_a_addr; rq_pb <= cfg_b_addr;
                bl_cnt <= 0;
                if (!cfg_flags[4]) begin
                    rqs <= RQ_LUT;
                    rq_valid <= 1'b1; rq_addr <= cfg_lut_addr; rq_tag <= TAG_L;
                rq_len <= cfg_flags[8] ? (cfg_flags[13] ? 20'd6400 : 20'd5120) :
                          (cfg_flags[9] ? 20'd4096 : 20'd2048);
                end else begin
                    rqs <= cfg_flags[5] ? RQ_TAB : RQ_ROWS;
                end
            end else begin
                case (rqs)
                    RQ_LUT: if (rq_fire) rqs <= btab ? RQ_TAB : RQ_ROWS;
                    RQ_TAB: if (!rq_valid) begin
                        if (M == 12'd0) begin
                            rqs <= RQ_ROWS;
                        end else begin
                            rq_valid <= 1'b1; rq_addr <= cfg_btab_addr;
                            rq_len <= lnc ? {5'd0, M, 3'b000} : {6'd0, M, 2'b00}; rq_tag <= TAG_T;
                            rqs <= RQ_TABW;
                        end
                    end
                    RQ_TABW: if (tab_ready) rqs <= RQ_ROWS;
                    RQ_ROWS: if (!rq_valid || rq_fire) begin
                        if (rq_row == M) begin
                            rqs <= RQ_DONE;
                        end else if (rq_row < rows_done + 12'd2) begin
                            if (rq_half == 2'd0) begin
                                // a stride-0 A row is only requested for row 0
                                rq_valid <= !(a_once && rq_row != 12'd0);
                                rq_addr <= rq_pa;
                                rq_len  <= bca ? 20'd1 : {8'd0, N};
                                rq_tag  <= TAG_A;
                                rq_pa   <= rq_pa + cfg_a_stride;
                                rq_half <= 2'd1;
                            end else if (rq_half == 2'd2) begin
                                // chain mode: the row's C row (C once: row 0 only)
                                rq_valid <= !(c_once && rq_row != 12'd0);
                                rq_addr <= ctab_ram[rq_row[7:0]];
                                rq_len  <= {8'd0, N};
                                rq_tag  <= TAG_T;
                                rq_half <= 2'd0;
                                rq_row  <= rq_row + 12'd1;
                            end else begin
                                rq_valid <= !(b_once && rq_row != 12'd0) && !b_reuse;
                                rq_addr <= btab ? b_entry : rq_pb;
                                if (btab) begin
                                    b_prev <= b_entry;
                                    if (!b_reuse) bl_cnt <= bl_cnt + 12'd1;
                                end
                                rq_len  <= bcb ? 20'd1 : {8'd0, N};
                                rq_tag  <= TAG_B;
                                rq_pb   <= rq_pb + cfg_b_stride;
                                if (lnc) begin
                                    rq_half <= 2'd2;
                                end else begin
                                    rq_half <= 2'd0;
                                    rq_row  <= rq_row + 12'd1;
                                end
                            end
                        end
                    end
                    RQ_DONE: if (!busy) rqs <= RQ_IDLE;
                    default: ;
                endcase
            end
        end
    end

    always @(posedge clk) if (bq_push) bq[bq_wp] <= b_reuse ? bl_cnt - 12'd1 : bl_cnt;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bq_wp <= 0; bq_rp <= 0; bq_n <= 0;
        end else if (start) begin
            bq_wp <= 0; bq_rp <= 0; bq_n <= 0;
        end else begin
            if (bq_push) bq_wp <= bq_wp + 2'd1;
            if (bq_pop)  bq_rp <= bq_rp + 2'd1;
            bq_n <= bq_n + (bq_push ? 3'd1 : 3'd0) - (bq_pop ? 3'd1 : 3'd0);
        end
    end
    wire [11:0] bq_head = bq[bq_rp];

    // ------------------------------------------------------------------
    // loader
    // ------------------------------------------------------------------
    reg [10:0] ll_i;             // LUT word
    reg [ 9:0] la_i, lb_i, lc_i; // word in row
    reg [11:0] la_row, lb_row;   // rows loaded
    reg [11:0] lc_row;           // chain mode: C rows loaded
    reg        lut_ready;
    wire [9:0] na = bca ? 10'd1 : NW;
    wire [9:0] nb = bcb ? 10'd1 : NW;

    // LUT writes go through one register stage (the read data bus fans out
    // to the 4 LUT RAMs, one per lane, below). Reads start at
    // least 3 cycles after lut_ready_d, so the delayed last write is always in
    // place.
    reg        lw_v;
    reg [10:0] lw_a;
    reg [31:0] lw_d;
    always @(posedge clk) begin
        lw_v <= rd_valid && rd_tag == TAG_L;
        lw_a <= ll_i;
        lw_d <= rd_data;
    end

    // row buffers: 2 slots x 128 words (N <= 512). The address registers keep
    // their old widths; each RAM takes the slot bit(s) and word bits [6:0]
    // (the higher word bits are 0 for N <= 512).
    reg        bufa_we, bufb_we;
    reg [ 9:0] bufa_wa, bufb_wa;
    reg [31:0] buf_wd;
    wire [31:0] bufa_rd, bufb_rd;
    reg  [ 9:0] buf_ra_a, buf_ra_b;
    npu_sdp_ram #(.DEPTH(256), .AW(8)) u_bufa (
        .clk(clk), .we({4{bufa_we}}), .waddr({bufa_wa[9], bufa_wa[6:0]}), .wdata(buf_wd),
        .raddr({buf_ra_a[9], buf_ra_a[6:0]}), .rdata(bufa_rd));
    npu_sdp_ram #(.DEPTH(256), .AW(8)) u_bufb (
        .clk(clk), .we({4{bufb_we}}), .waddr({bufb_wa[9], bufb_wa[6:0]}), .wdata(buf_wd),
        .raddr({buf_ra_b[9], buf_ra_b[6:0]}), .rdata(bufb_rd));

    // fused LayerNorm: rows of x (2 slots, written by the collector, read by
    // the SQD rows) and the MEAN thresholds T
    reg        xb_we;
    reg [ 9:0] xb_wa;
    reg [31:0] xb_wd;
    wire [31:0] xb_rd;
    reg  [ 9:0] xb_ra;
    npu_sdp_ram #(.DEPTH(256), .AW(8)) u_bufx (
        .clk(clk), .we({4{xb_we}}), .waddr({xb_wa[9], xb_wa[6:0]}), .wdata(xb_wd),
        .raddr({xb_ra[9], xb_ra[6:0]}), .rdata(xb_rd));
    (* ram_style = "distributed" *) reg [31:0] th_ram [0:255];
    // chain mode: C rows, 4 slots (row r in slot r % 4)
    reg        bufc_we;
    reg [10:0] bufc_wa;
    wire [31:0] bufc_rd;
    reg  [10:0] buf_ra_c;
    npu_sdp_ram #(.DEPTH(512), .AW(9)) u_bufc (
        .clk(clk), .we({4{bufc_we}}), .waddr({bufc_wa[10:9], bufc_wa[6:0]}), .wdata(buf_wd),
        .raddr({buf_ra_c[10:9], buf_ra_c[6:0]}), .rdata(bufc_rd));
    always @(posedge clk) if (lw_v && lw_a[10:8] == 3'b100) th_ram[lw_a[7:0]] <= lw_d;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ll_i <= 0; la_i <= 0; lb_i <= 0; la_row <= 0; lb_row <= 0; lut_ready <= 1'b0;
            bufa_we <= 0; bufb_we <= 0; bufa_wa <= 0; bufb_wa <= 0; buf_wd <= 0;
            lt_i <= 0; tab_ready <= 1'b0;
            lc_i <= 0; lc_row <= 0; bufc_we <= 1'b0; bufc_wa <= 0;
        end else begin
            bufa_we <= 1'b0; bufb_we <= 1'b0; bufc_we <= 1'b0;
            if (start) begin
                ll_i <= 0; la_i <= 0; lb_i <= 0; la_row <= 0; lb_row <= 0;
                lc_i <= 0; lc_row <= 0;
                lut_ready <= cfg_flags[4];
                lt_i <= 0; tab_ready <= 1'b0;
            end else if (rd_valid) begin
                if (tab_we) begin
                    lt_i <= lt_i + 9'd1;
                    if ({3'd0, lt_i} == (lnc ? {M[10:0], 1'b0} : M) - 12'd1) tab_ready <= 1'b1;
                end
                buf_wd <= rd_data;
                case (rd_tag)
                    TAG_L: begin
                        ll_i <= ll_i + 11'd1;
                        if (ll_i == (lnf ? (lnd ? 11'd1599 : 11'd1279) : (lnc ? 11'd1023 : 11'd511)))
                            lut_ready <= 1'b1;
                    end
                    TAG_A: begin
                        bufa_we <= 1'b1;
                        bufa_wa <= {la_row[0], la_i[8:0]};
                        if (la_i == na - 10'd1) begin la_i <= 0; la_row <= la_row + 12'd1; end
                        else la_i <= la_i + 10'd1;
                    end
                    TAG_B: begin
                        bufb_we <= 1'b1;
                        bufb_wa <= {lb_row[0], lb_i[8:0]};
                        if (lb_i == nb - 10'd1) begin lb_i <= 0; lb_row <= lb_row + 12'd1; end
                        else lb_i <= lb_i + 10'd1;
                    end
                    TAG_T: if (busy && tab_ready && lnc) begin   // chain mode: a C row
                        bufc_we <= 1'b1;
                        bufc_wa <= {lc_row[1:0], lc_i[8:0]};
                        if (lc_i == NW - 10'd1) begin lc_i <= 0; lc_row <= lc_row + 12'd1; end
                        else lc_i <= lc_i + 10'd1;
                    end
                    default: ;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------
    // compute issue: up to four elements per cycle, one 32-bit buffer word of
    // each non-broadcast input. An output segment (8 bytes) is two issues.
    // ------------------------------------------------------------------
    reg        cs_fin;
    reg [11:0] cs_row;
    reg [11:0] cs_e;           // element index (multiple of 4)
    reg [31:0] cs_rowaddr;     // y + row*ys
    reg [ 3:0] seg_inflight;   // segments started, not yet handed to the writer
    // fused LayerNorm: the SQD row and its element index (issued interleaved
    // with the ADD rows, alternating when both can go), and the number of
    // rows whose m is known
    reg [11:0] sq_row;
    reg [11:0] sq_e;
    reg [31:0] sq_rowaddr;     // chain mode: Y row of the second step
    reg        prio_sq;
    reg [11:0] xr_cnt;         // chain mode: rows of xs complete in the x buffer
    reg [11:0] m_cnt;
    reg  [7:0] m_buf0, m_buf1;

    // the loader's buffer write lands one cycle after its row counter moves,
    // so compare against delayed copies to avoid reading a word being written
    reg [11:0] la_row_d, lb_row_d, lc_row_d;
    reg        lut_ready_d;
    always @(posedge clk) begin
        la_row_d <= start ? 12'd0 : la_row;
        lb_row_d <= start ? 12'd0 : lb_row;
        lc_row_d <= start ? 12'd0 : lc_row;
        lut_ready_d <= start ? 1'b0 : lut_ready;
    end
    wire a_ok = a_once ? (la_row_d != 12'd0) : (la_row_d > cs_row);
    wire b_ok = btab   ? (bq_n != 3'd0 && lb_row_d > bq_head) :
                b_once ? (lb_row_d != 12'd0) : (lb_row_d > cs_row);
    // ADD row (the only kind without the fused mode). Fused: ADD row r
    // overwrites the x buffer slot of SQD row r - 2, which must be issued.
    wire add_rdy    = (cs_row != M) && a_ok && b_ok && lut_ready_d &&
                      (!(lnf || lnc) || ({1'b0, sq_row} + 13'd2 > {1'b0, cs_row}));
    wire seg_start  = (cs_e[2:0] == 3'd0);
    wire [11:0] left = N - cs_e;              // elements left in the row (>= 1)
    wire last_quad  = (left <= 12'd4);
    wire seg_end    = cs_e[2] || last_quad;
    // SQD row (fused): needs its m
    wire [11:0] sq_left = N - sq_e;
    wire sq_last    = (sq_left <= 12'd4);
    wire sq_seg_start = (sq_e[2:0] == 3'd0);
    wire sq_seg_end = sq_e[2] || sq_last;
    // LN_DEDUP state used here and by the collector (logic at the end)
    reg  [ 8:0] dd_done;      // rows through the dedup
    wire        wo_fire;      // the D block writer sends a segment this cycle
    reg  [31:0] wo_addr;
    wire [63:0] wo_data;
    reg         wo_done;      // D block written
    // second step: fused mode needs m, chain mode the xs row and the C row;
    // LN_DEDUP: row r - 4 through the dedup (its row FIFO has 4 entries)
    wire sq_rdy     = (sq_row != M) &&
                      (!lnd || ({1'b0, sq_row} < {4'd0, dd_done} + 13'd4)) &&
                      ((lnf && (m_cnt > sq_row)) || (lnc && (xr_cnt > sq_row) &&
                        (c_once ? (lc_row_d != 12'd0) : (lc_row_d > sq_row))));
    // Writer room: a data segment is counted when it starts, a row sum when
    // the row's last quad issues. With row sums, keep room for both.
    // Fused LayerNorm: ADD rows write data, SQD rows write one sum each.
    // Chain mode: only the second step writes (Y).
    wire wr_room    = (rsum || lnf) ? ({1'b0, seg_inflight} + 5'd2 <= {1'b0, seg_space})
                                    : ({1'b0, seg_inflight} < {1'b0, seg_space});
    wire add_sum    = rsum && !lnf && !lnc && last_quad;
    wire add_seg    = seg_start && !lnc;
    wire sq_need    = lnc ? sq_seg_start : sq_last;
    wire add_can    = add_rdy && (!(add_seg || add_sum) || wr_room);
    wire sq_can     = sq_rdy && (!sq_need || wr_room);
    wire sel_sq     = sq_can && (!add_can || prio_sq);
    wire can_issue  = busy && !cs_fin && (add_can || sq_can);
    wire data_seg_issue = can_issue && !noy && (sel_sq ? (lnc && sq_seg_start) : add_seg);
    assign bq_pop = can_issue && !sel_sq && last_quad && btab;
    wire sum_seg_issue  = can_issue && (sel_sq ? (lnf && sq_last) : add_sum);

    // stage 1 metadata (aligned with RAM output); pos = which half of the
    // segment, cnt = valid elements (1..4), rl = last quad of a row
    reg        s1_v, s1_end, s1_pos, s1_rl, s1_ph, s1_par;
    reg [ 2:0] s1_cnt;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cs_fin <= 1'b0; cs_row <= 0; cs_e <= 0; cs_rowaddr <= 0; rows_done <= 0;
            s1_v <= 1'b0; s1_ph <= 1'b0; s1_par <= 1'b0; sq_row <= 0; sq_e <= 0; prio_sq <= 1'b0;
            sq_rowaddr <= 0;
        end else begin
            s1_v <= 1'b0;
            if (start) begin
                cs_fin <= (cfg_m[11:0] == 12'd0); cs_row <= 0; cs_e <= 0; rows_done <= 0;
                cs_rowaddr <= cfg_y_addr; sq_row <= 0; sq_e <= 0; prio_sq <= 1'b0;
                sq_rowaddr <= cfg_y_addr;
            end else if (can_issue) begin
                s1_v    <= 1'b1;
                s1_ph   <= sel_sq;
                s1_par  <= sq_row[0];
                prio_sq <= !sel_sq;
                if (sel_sq) begin
                    s1_cnt <= sq_last ? sq_left[2:0] : 3'd4;
                    s1_end <= sq_seg_end;
                    s1_pos <= sq_e[2];
                    s1_rl  <= sq_last;
                    if (sq_last) begin
                        sq_e <= 0;
                        sq_row <= sq_row + 12'd1;
                        sq_rowaddr <= sq_rowaddr + cfg_y_stride;
                        if (sq_row == M - 12'd1) cs_fin <= 1'b1;
                    end else begin
                        sq_e <= sq_e + 12'd4;
                    end
                end else begin
                    s1_cnt <= last_quad ? left[2:0] : 3'd4;
                    s1_end <= seg_end;
                    s1_pos <= cs_e[2];
                    s1_rl  <= last_quad;
                    if (last_quad) begin
                        cs_e <= 0;
                        cs_row <= cs_row + 12'd1;
                        rows_done <= rows_done + 12'd1;
                        cs_rowaddr <= cs_rowaddr + cfg_y_stride;
                        if (!lnf && !lnc && cs_row == M - 12'd1) cs_fin <= 1'b1;
                    end else begin
                        cs_e <= cs_e + 12'd4;
                    end
                end
            end
        end
    end
    always @(*) begin
        buf_ra_a = {a_once ? 1'b0 : cs_row[0], bca ? 9'd0 : cs_e[10:2]};
        buf_ra_b = {btab ? bq_head[0] : (b_once ? 1'b0 : cs_row[0]), bcb ? 9'd0 : cs_e[10:2]};
        xb_ra    = {sq_row[0], sq_e[10:2]};
        buf_ra_c = {c_once ? 2'b00 : sq_row[1:0], sq_e[10:2]};
    end
    wire [7:0] m_s1 = s1_par ? m_buf1 : m_buf0;   // m of the SQD row in stage 1

    // segment metadata queue: pushed at segment start
    // The queue keeps the issuing stream's row address and element apart and
    // adds them when the segment leaves (timing, 105 MHz: sel_sq arrives
    // late, through the writer's space, the B queue head and can_issue; in
    // front of a 32-bit adder it did not fit, even with the select after two
    // adders, which synthesis folded back into the adder's first LUTs)
    reg [31:0] mq_base [0:7];
    reg [11:0] mq_e    [0:7];
    reg [ 2:0] mq_wp, mq_rp;
    always @(posedge clk) if (data_seg_issue) begin
        mq_base[mq_wp] <= sel_sq ? sq_rowaddr : cs_rowaddr;
        mq_e[mq_wp]    <= sel_sq ? sq_e : cs_e;
    end

    // control of stages 2..7 (stage 2: bytes, 3: LUT values, 4..7: arithmetic;
    // index 0 of the p* registers = stage 4)
    reg        s2_v, s2_end, s2_pos, s2_rl, s3_v, s3_end, s3_pos, s3_rl, s2_ph, s3_ph;
    reg [ 2:0] s2_cnt, s3_cnt;
    reg [ 3:0] pv, pend, ppos, prl, pph;
    reg [ 2:0] pcnt [0:3];
    integer k;
    always @(posedge clk) begin
        s2_v <= s1_v; s2_end <= s1_end; s2_pos <= s1_pos; s2_cnt <= s1_cnt; s2_rl <= s1_rl;
        s3_v <= s2_v; s3_end <= s2_end; s3_pos <= s2_pos; s3_cnt <= s2_cnt; s3_rl <= s2_rl;
        s2_ph <= s1_ph; s3_ph <= s2_ph;
        pv[0] <= s3_v; pend[0] <= s3_end; ppos[0] <= s3_pos; pcnt[0] <= s3_cnt; prl[0] <= s3_rl;
        pph[0] <= s3_ph;
        for (k = 1; k < 4; k = k + 1) begin
            pv[k] <= pv[k-1]; pend[k] <= pend[k-1]; ppos[k] <= ppos[k-1]; pcnt[k] <= pcnt[k-1];
            prl[k] <= prl[k-1]; pph[k] <= pph[k-1];
        end
    end

    // four lanes: lane j takes byte j of the word (byte 0 when broadcast).
    // Each lane has its own copy of the tables in one dual-port block RAM
    // (words 0..255 = LA, 256..511 = LB, 512..767 = LA2, 768..1023 = LB2):
    // port A takes the LUT writes and reads LA / LA2, port B reads LB / LB2.
    // Writes never overlap compute reads. SQD rows of the fused mode read x
    // from the x buffer and m (the same for the whole row) as B.
    wire [31:0] q_word;        // requantized outputs, lane j in byte j
    wire [ 3:0] q_vs;          // all lanes agree; lane 0 is used
    wire [27:0] q_tags;        // {ph, cnt, rl, end, pos} per lane; lane 0 is used
    genvar j;
    generate for (j = 0; j < 4; j = j + 1) begin : g_lane
        (* ram_style = "block" *) reg [31:0] lut [0:1023];

        reg        [ 7:0] s2_a, s2_b;
        reg        [31:0] s3_A, s3_B;
        reg        [31:0] s4_sum, s5_sum, s6_sum, s7_v;
        reg        [17:0] s4_pa, s4_pb;
        reg signed [17:0] s5_ma, s5_mb;
        reg signed [35:0] s6_p;
        always @(posedge clk) begin
            s2_a <= s1_ph ? xb_rd[8*j +: 8] : (bca ? bufa_rd[7:0] : bufa_rd[8*j +: 8]);
            s2_b <= s1_ph ? (lnc ? bufc_rd[8*j +: 8] : m_s1) : (bcb ? bufb_rd[7:0] : bufb_rd[8*j +: 8]);
        end
        wire [9:0] pa_addr = lw_v ? lw_a[9:0] : {s2_ph, 1'b0, s2_a};
        always @(posedge clk) begin        // port A
            if (lw_v && !lw_a[10]) lut[pa_addr] <= lw_d;
            s3_A <= lut[pa_addr];
        end
        always @(posedge clk)              // port B
            s3_B <= lut[{s2_ph, 1'b1, s2_b}];
        always @(posedge clk) begin
            s4_sum <= s3_A + s3_B;
            s4_pa  <= s3_A[17:0];
            s4_pb  <= s3_B[17:0];

            s5_ma  <= (mode == 2'd1 && !pph[0]) ? s4_pa : s4_sum[17:0];
            s5_mb  <= (mode == 2'd1 && !pph[0]) ? s4_pb : s4_sum[17:0];
            s5_sum <= s4_sum;

            s6_p   <= s5_ma * s5_mb;
            s6_sum <= s5_sum;

            // first step: the op's mode; second step: SQD (fused) or ADD (chain)
            s7_v   <= (pph[2] ? lnc : (mode == 2'd0)) ? s6_sum : s6_p[31:0];
        end

        npu_requant2 #(.TAGW(7)) u_q (
            .clk(clk), .in_valid(pv[3]), .in_sel(pph[3]), .in_acc(s7_v),
            .in_tag({pph[3], pcnt[3], prl[3], pend[3], ppos[3]}),
            .mult(cfg_mult), .mult2(cfg_mult2), .lshift(ls), .lshift2(ls2),
            .rshift(rs), .rshift2(rs2), .zp(cfg_zp), .zp2(cfg_zp2),
            .act_min(cfg_act_min), .act_min2(cfg_act_min2),
            .act_max(cfg_act_max), .act_max2(cfg_act_max2),
            .out_valid(q_vs[j]), .out_q(q_word[8*j +: 8]), .out_tag(q_tags[7*j +: 7]));
    end endgenerate
    wire       q_v   = q_vs[0];
    wire [6:0] q_tag = q_tags[6:0];

    // collector: two issues fill one 8-byte segment. Bytes past cnt are left
    // over from earlier words; seg_nbytes keeps them from being written.
    wire [2:0]  q_cnt = q_tag[5:3];
    wire        q_rl  = q_tag[2];
    wire        q_end = q_tag[1];
    wire        q_pos = q_tag[0];
    wire        q_ph  = q_tag[6];
    reg  [63:0] col;
    wire [63:0] col_next = q_pos ? {q_word, col[31:0]} : {col[63:32], q_word};

    // row sums: the valid bytes of each word (stage A), then the running sum
    // of the row (stage B). |sum| <= 128 * 2048, so 20 bits are enough.
    wire signed [7:0] qb0 = q_word[7:0],   qb1 = q_word[15:8];
    wire signed [7:0] qb2 = q_word[23:16], qb3 = q_word[31:24];
    reg               qa_v, qa_rl, qa_ph;
    reg  signed [9:0] qa_sum;
    reg  signed [19:0] row_acc, sq_acc;      // ADD rows, SQD rows (fused)
    wire signed [19:0] row_total = row_acc + qa_sum;
    wire signed [19:0] sq_total  = sq_acc + qa_sum;
    reg                sum_pend;   // a finished row sum waits for the writer port
    reg         [31:0] sum_word;
    reg  [31:0]        sum_ptr;
    always @(posedge clk) begin
        qa_v   <= q_v;
        qa_rl  <= q_v && q_rl;
        qa_ph  <= q_ph;
        qa_sum <= qb0 + (q_cnt > 3'd1 ? qb1 : 8'sd0) + (q_cnt > 3'd2 ? qb2 : 8'sd0) +
                  (q_cnt > 3'd3 ? qb3 : 8'sd0);
    end

    // Data segments have the port first (their bytes are only valid in this
    // cycle); a pending row sum goes out in the next free cycle. With N >= 5
    // a row has fewer data segments than cycles, so a sum always leaves
    // before the next row's sum is ready.
    wire data_emit = q_v && q_end && !noy && (q_ph == lnc);

    // X bank write (chain mode, flags[11]): each word of y (second step, in
    // row order) to bank xq_bank at xq_base + xq_i; one register stage
    reg [ 4:0] xq_bank;
    reg [11:0] xq_base;
    reg [ 9:0] xq_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xbo_v <= 1'b0; xbo_bank <= 0; xbo_wa <= 0; xbo_wd <= 0;
            xq_bank <= 0; xq_base <= 0; xq_i <= 0;
        end else begin
            xbo_v <= 1'b0;
            if (start) begin
                xq_bank <= 0; xq_i <= 0;
                xq_base <= cfg_flags[12] ? 12'd3072 : 12'd0;
            end else if (xbw && q_v && q_ph) begin
                xbo_v    <= 1'b1;
                xbo_bank <= xq_bank;
                xbo_wa   <= xq_base + {2'd0, xq_i};
                xbo_wd   <= q_word;
                if (q_rl) begin
                    xq_i <= 0;
                    if (xq_bank == 5'd24) begin
                        xq_bank <= 0;
                        xq_base <= xq_base + {2'd0, NW};
                    end else begin
                        xq_bank <= xq_bank + 5'd1;
                    end
                end else begin
                    xq_i <= xq_i + 10'd1;
                end
            end
        end
    end

    // fused LayerNorm: x words into the x buffer (ADD rows, in order), then
    // m from each ADD row's sum by binary search over T (two cycles a step:
    // read, compare). sp_*: a row sum waiting for the search.
    reg        xw_slot;
    reg [ 8:0] xw_i;
    reg        sp_v, sr_busy, sr_cmp, m_wpar, sq_opar, xr_inc;
    reg [31:0] sp_s, sr_s, sr_th;
    reg [ 7:0] sr_pos;
    reg [ 2:0] sr_i;
    wire [7:0] sr_bit   = 8'd1 << sr_i;
    wire [7:0] sr_probe = sr_pos | (sr_bit - 8'd1);
    wire [7:0] sr_next  = ($signed(sr_th) <= $signed(sr_s)) ? (sr_pos | sr_bit) : sr_pos;
    wire       sum_x_done = lnf && qa_v && qa_rl && !qa_ph;
    always @(posedge clk) begin
        xb_we <= (lnf || lnc) && q_v && !q_ph;
        xb_wa <= {xw_slot, xw_i};
        xb_wd <= q_word;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xw_slot <= 1'b0; xw_i <= 0; sp_v <= 1'b0; sp_s <= 0; sr_busy <= 1'b0; sr_cmp <= 1'b0;
            sr_s <= 0; sr_th <= 0; sr_pos <= 0; sr_i <= 0; m_wpar <= 1'b0; m_cnt <= 0;
            m_buf0 <= 0; m_buf1 <= 0; xr_inc <= 1'b0; xr_cnt <= 0;
        end else if (start) begin
            xw_slot <= 1'b0; xw_i <= 0; sp_v <= 1'b0; sr_busy <= 1'b0; sr_cmp <= 1'b0;
            m_wpar <= 1'b0; m_cnt <= 0; xr_inc <= 1'b0; xr_cnt <= 0;
        end else begin
            if ((lnf || lnc) && q_v && !q_ph) begin
                if (q_rl) begin xw_i <= 0; xw_slot <= ~xw_slot; end
                else xw_i <= xw_i + 9'd1;
            end
            // chain mode: a row of xs is complete once its last word is in
            // the x buffer (written one cycle after q)
            xr_inc <= lnc && q_v && !q_ph && q_rl;
            if (xr_inc) xr_cnt <= xr_cnt + 12'd1;
            // a row sum waits in sp_* until the search is free
            if (sum_x_done) begin
                sp_v <= 1'b1; sp_s <= {{12{row_total[19]}}, row_total};
            end else if (!sr_busy && sp_v) begin
                sp_v <= 1'b0;
            end
            if (!sr_busy) begin
                if (sp_v) begin
                    sr_busy <= 1'b1; sr_cmp <= 1'b0; sr_s <= sp_s; sr_pos <= 0; sr_i <= 3'd7;
                end
            end else if (!sr_cmp) begin
                sr_th <= th_ram[sr_probe];
                sr_cmp <= 1'b1;
            end else begin
                sr_pos <= sr_next;
                sr_cmp <= 1'b0;
                if (sr_i == 3'd0) begin
                    sr_busy <= 1'b0;
                    if (m_wpar) m_buf1 <= sr_next ^ 8'h80; else m_buf0 <= sr_next ^ 8'h80;
                    m_wpar <= ~m_wpar;
                    m_cnt <= m_cnt + 12'd1;
                end else begin
                    sr_i <= sr_i - 3'd1;
                end
            end
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col <= 0; mq_wp <= 0; mq_rp <= 0; seg_inflight <= 0; sum_ptr <= 0;
            seg_valid <= 1'b0; seg_addr <= 0; seg_nbytes <= 0; seg_data <= 0;
            row_acc <= 0; sq_acc <= 0; sum_pend <= 1'b0; sum_word <= 0; sq_opar <= 1'b0;
        end else begin
            seg_valid <= 1'b0;
            seg_inflight <= seg_inflight + (data_seg_issue ? 4'd1 : 4'd0)
                                         + (sum_seg_issue ? 4'd1 : 4'd0)
                                         + (wo_fire ? 4'd1 : 4'd0)
                                         - (seg_valid ? 4'd1 : 4'd0);
            if (data_seg_issue) mq_wp <= mq_wp + 3'd1;
            if (q_v && (q_ph == lnc)) col <= col_next;
            if (data_emit) begin
                seg_valid  <= 1'b1;
                seg_addr   <= mq_base[mq_rp] + {20'd0, mq_e[mq_rp]};
                seg_nbytes <= {1'b0, q_pos, 2'b00} + {1'b0, q_cnt};
                seg_data   <= col_next;
                mq_rp <= mq_rp + 3'd1;
            end else if (sum_pend) begin
                seg_valid  <= 1'b1;
                seg_addr   <= sum_ptr;
                seg_nbytes <= 4'd4;
                seg_data   <= {32'd0, sum_word};
                sum_ptr    <= sum_ptr + 32'd4;
                sum_pend   <= 1'b0;
            end else if (wo_fire) begin   // D block (LN_DEDUP), after the data
                seg_valid  <= 1'b1;
                seg_addr   <= wo_addr;
                seg_nbytes <= 4'd8;
                seg_data   <= wo_data;
            end
            if (qa_v) begin
                if (qa_ph) sq_acc  <= qa_rl ? 20'sd0 : sq_total;
                else       row_acc <= qa_rl ? 20'sd0 : row_total;
                if (qa_rl && lnf && qa_ph) begin   // SQD row: {m, sum}
                    sum_pend <= 1'b1;
                    sum_word <= {sq_opar ? m_buf1 : m_buf0, {4{sq_total[19]}}, sq_total};
                    sq_opar  <= ~sq_opar;
                end else if (qa_rl && rsum && !lnf) begin
                    sum_pend <= 1'b1; sum_word <= {{12{row_total[19]}}, row_total};
                end
            end
            if (start) begin
                mq_wp <= 0; mq_rp <= 0; sum_ptr <= cfg_sum_addr;
                row_acc <= 0; sq_acc <= 0; sum_pend <= 1'b0; sq_opar <= 1'b0;
            end
        end
    end

    // ------------------------------------------------------------------
    // LN_DEDUP (flags[13]): r search, row dedup and the D block writer
    // ------------------------------------------------------------------
    (* ram_style = "distributed" *) reg [31:0] u_ram [0:255];   // U: r thresholds
    (* ram_style = "distributed" *) reg [31:0] vr_ram [0:63];   // Vr: r values, 4 a word
    always @(posedge clk) if (lw_v && lw_a[10:8] == 3'b101) u_ram[lw_a[7:0]] <= lw_d;
    always @(posedge clk) if (lw_v && lw_a[10:6] == 5'b11000) vr_ram[lw_a[5:0]] <= lw_d;

    // row FIFO: {m, SQD row sum} of each finished SQD row (the same values
    // as its row sum word)
    reg  [27:0] df_q [0:3];
    reg  [ 1:0] df_wp, df_rp;
    reg  [ 2:0] df_n;
    wire        dd_push = lnd && qa_v && qa_rl && qa_ph;
    wire [27:0] df_head = df_q[df_rp];
    always @(posedge clk) if (dd_push) df_q[df_wp] <= {sq_opar ? m_buf1 : m_buf0, sq_total};

    // dedup FSM, one row at a time: DD_SRCH finds r (8 steps of read +
    // compare, as the m search), DD_RV reads it, DD_RL looks up / adds r,
    // DD_PR probes the pair table (linear probing), DD_ST stores the row.
    localparam DD_IDLE = 3'd0, DD_SRCH = 3'd1, DD_RV = 3'd2, DD_RL = 3'd3,
               DD_PR = 3'd4, DD_ST = 3'd5, DD_RH = 3'd6;
    reg  [ 2:0] dd_st;
    reg  [31:0] sd_s, sd_th;
    reg  [ 7:0] sd_m, sd_pos, sd_rv;
    reg  [ 2:0] sd_i;
    reg         sd_cmp;
    reg  [15:0] sd_key;
    reg  [ 8:0] sd_h;
    reg  [16:0] cur_roff, cur_toff;    // the row's rg / t row offsets (index * N)
    reg  [ 8:0] k1, k2;                // distinct r, distinct pairs
    reg  [17:0] r_next, p_next;        // offset of the next new r / pair
    reg  [255:0] r_val;                // r seen in this op
    reg  [511:0] p_val;                // pair table slot used in this op
    (* ram_style = "distributed" *) reg [16:0] r_off [0:255];      // r -> rg offset
    (* ram_style = "distributed" *) reg [15:0] p_key [0:511];      // slot -> key (m, r)
    (* ram_style = "distributed" *) reg [16:0] p_off [0:511];      // slot -> t offset
    (* ram_style = "distributed" *) reg [16:0] row_roff [0:255];   // row -> rg offset
    (* ram_style = "distributed" *) reg [16:0] row_toff [0:255];   // row -> t offset
    (* ram_style = "distributed" *) reg [16:0] pr_roff [0:255];    // pair -> rg offset
    wire [ 7:0] sd_bit   = 8'd1 << sd_i;
    wire [ 7:0] sd_probe = sd_pos | (sd_bit - 8'd1);
    wire [ 7:0] sd_next  = ($signed(sd_th) <= $signed(sd_s)) ? (sd_pos | sd_bit) : sd_pos;
    wire [31:0] vr_w     = vr_ram[sd_pos[7:2]];
    // r_val[sd_rv] read in DD_RH, one cycle before DD_RL uses it (timing,
    // 105 MHz: the 256:1 read was in front of the urb / r_off write enables).
    // r_val only changes in DD_RL, so the value read is current.
    reg         r_hit_r;
    wire        r_hit    = r_hit_r;
    wire [16:0] r_off_q  = r_off[sd_rv];
    // p_val[sd_h] for the DD_PR probe, read one cycle ahead into a register
    // (timing, 100 MHz: the 512:1 read was in front of the write enables of
    // p_key / p_off / pr_roff / umb). sd_h is set in DD_RL (to the key's hash)
    // or moved to sd_h + 1 by a failed probe; p_val itself changes only in the
    // DD_PR cycle that ends the probe, so the early read is the same value.
    reg         p_used_r;
    wire        p_used   = p_used_r;
    wire [15:0] p_key_q  = p_key[sd_h];
    wire [16:0] p_off_q  = p_off[sd_h];
    wire [15:0] key_rl   = {sd_m, sd_rv};
    wire        dd_new_r = (dd_st == DD_RL) && !r_hit;
    wire        dd_new_p = (dd_st == DD_PR) && !p_used;
    always @(posedge clk) begin
        if (dd_new_r) r_off[sd_rv] <= r_next[16:0];
        if (dd_new_p) begin
            p_key[sd_h] <= sd_key;
            p_off[sd_h] <= p_next[16:0];
            pr_roff[k2[7:0]] <= cur_roff;
        end
        if (dd_st == DD_ST) begin
            row_roff[dd_done[7:0]] <= cur_roff;
            row_toff[dd_done[7:0]] <= cur_toff;
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dd_st <= DD_IDLE; dd_done <= 0; df_wp <= 0; df_rp <= 0; df_n <= 0;
            k1 <= 0; k2 <= 0; r_next <= 0; p_next <= 0; r_val <= 0; p_val <= 0;
            sd_s <= 0; sd_th <= 0; sd_m <= 0; sd_pos <= 0; sd_rv <= 0; sd_i <= 0; sd_cmp <= 1'b0;
            sd_key <= 0; sd_h <= 0; cur_roff <= 0; cur_toff <= 0;
            p_used_r <= 1'b0; r_hit_r <= 1'b0;
        end else if (start) begin
            dd_st <= DD_IDLE; dd_done <= 0; df_wp <= 0; df_rp <= 0; df_n <= 0;
            k1 <= 0; k2 <= 0; r_next <= 0; p_next <= 0; r_val <= 0; p_val <= 0;
        end else begin
            if (dd_push) df_wp <= df_wp + 2'd1;
            df_n <= df_n + (dd_push ? 3'd1 : 3'd0) - ((dd_st == DD_ST) ? 3'd1 : 3'd0);
            case (dd_st)
                DD_IDLE: if (df_n != 3'd0) begin
                    sd_m <= df_head[27:20];
                    sd_s <= {{12{df_head[19]}}, df_head[19:0]};
                    sd_pos <= 8'd0; sd_i <= 3'd7; sd_cmp <= 1'b0;
                    dd_st <= DD_SRCH;
                end
                DD_SRCH: if (!sd_cmp) begin
                    sd_th <= u_ram[sd_probe];
                    sd_cmp <= 1'b1;
                end else begin
                    sd_pos <= sd_next;
                    sd_cmp <= 1'b0;
                    if (sd_i == 3'd0) dd_st <= DD_RV;
                    else sd_i <= sd_i - 3'd1;
                end
                DD_RV: begin
                    sd_rv <= vr_w[8 * sd_pos[1:0] +: 8];
                    dd_st <= DD_RH;
                end
                DD_RH: begin
                    r_hit_r <= r_val[sd_rv];
                    dd_st <= DD_RL;
                end
                DD_RL: begin
                    if (r_hit) begin
                        cur_roff <= r_off_q;
                    end else begin
                        r_val[sd_rv] <= 1'b1;
                        cur_roff <= r_next[16:0];
                        r_next <= r_next + {6'd0, N};
                        k1 <= k1 + 9'd1;
                    end
                    sd_key <= key_rl;
                    sd_h <= key_rl[8:0] ^ key_rl[15:7];   // (key ^ key >> 7) & 511
                    p_used_r <= p_val[key_rl[8:0] ^ key_rl[15:7]];
                    dd_st <= DD_PR;
                end
                DD_PR: if (p_used && p_key_q == sd_key) begin
                    cur_toff <= p_off_q;
                    dd_st <= DD_ST;
                end else if (!p_used) begin
                    p_val[sd_h] <= 1'b1;
                    cur_toff <= p_next[16:0];
                    p_next <= p_next + {6'd0, N};
                    k2 <= k2 + 9'd1;
                    dd_st <= DD_ST;
                end else begin
                    sd_h <= sd_h + 9'd1;
                    p_used_r <= p_val[sd_h + 9'd1];
                end
                DD_ST: begin
                    dd_done <= dd_done + 9'd1;
                    df_rp <= df_rp + 2'd1;
                    dd_st <= DD_IDLE;
                end
                default: dd_st <= DD_IDLE;
            endcase
        end
    end

    // ur / um bytes: 8 banks of 32 so one 8-byte segment reads all 8 at once
    reg  [ 4:0] wo_b;                  // byte segment index
    wire [63:0] ur_word, um_word;
    genvar ub;
    generate for (ub = 0; ub < 8; ub = ub + 1) begin : g_ub
        (* ram_style = "distributed" *) reg [7:0] urb [0:31];
        (* ram_style = "distributed" *) reg [7:0] umb [0:31];
        always @(posedge clk) begin
            if (dd_new_r && k1[2:0] == ub) urb[k1[7:3]] <= sd_rv;
            if (dd_new_p && k2[2:0] == ub) umb[k2[7:3]] <= sd_m;
        end
        wire [8:0] bi = {1'b0, wo_b, 3'b000} + ub;
        assign ur_word[8*ub +: 8] = (bi < k1) ? urb[wo_b] : 8'd0;
        assign um_word[8*ub +: 8] = (bi < k2) ? umb[wo_b] : 8'd0;
    end endgenerate

    // D block writer: after the last data / sum segment and the last row's
    // dedup. Table words two at a time (WO_LO, WO_HI, then WO_EM sends), then
    // the ur, um and count segments (WO_BYTES). A segment goes only when the
    // previous cycle sent none and the writer has room for two.
    localparam WO_IDLE = 3'd0, WO_LO = 3'd1, WO_HI = 3'd2, WO_EM = 3'd3,
               WO_BYTES = 3'd4, WO_DONE = 3'd5;
    reg  [ 2:0] wo_st;
    reg  [ 1:0] wo_reg;                // table region: 0 row_rg, 1 row_t, 2 pairs
    reg  [ 8:0] wo_i;                  // word in the region
    reg  [ 9:0] wo_left;               // table words left
    reg  [31:0] wo_lo, wo_hi;
    reg  [ 1:0] wo_bp;                 // byte part: 0 ur, 1 um, 2 counts
    wire [11:0] wo_m3  = {M[10:0], 1'b0} + M;
    wire [ 9:0] wo_wp  = (wo_m3[9:0] + 10'd2) & 10'h3FE;   // Wp
    wire [ 5:0] wo_mp8 = (M[8:0] + 9'd7) >> 3;            // Mp / 8
    wire [16:0] wo_off = (wo_reg == 2'd0) ? row_roff[wo_i[7:0]] :
                         (wo_reg == 2'd1) ? row_toff[wo_i[7:0]] : pr_roff[wo_i[7:0]];
    wire [31:0] wo_word = (wo_reg == 2'd2 && wo_i >= k2) ? cfg_dd_beta :
                          (((wo_reg == 2'd1) ? cfg_dd_b : cfg_dd_a) + {15'd0, wo_off});
    wire        wo_can = !seg_valid && (seg_space >= 4'd2) && !data_emit && !sum_pend;
    assign wo_fire = (wo_st == WO_EM || wo_st == WO_BYTES) && wo_can;
    assign wo_data = (wo_st == WO_EM) ? {wo_hi, wo_lo} :
                     (wo_bp == 2'd0) ? ur_word : (wo_bp == 2'd1) ? um_word :
                     {23'd0, k2, 23'd0, k1};
    wire        wo_last_i = (wo_reg != 2'd2) && (wo_i == M[8:0] - 9'd1);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wo_st <= WO_IDLE; wo_done <= 1'b0; wo_addr <= 0; wo_reg <= 0; wo_i <= 0; wo_left <= 0;
            wo_lo <= 0; wo_hi <= 0; wo_bp <= 0; wo_b <= 0;
        end else if (start) begin
            wo_st <= WO_IDLE; wo_done <= 1'b0;
        end else begin
            case (wo_st)
                WO_IDLE: if (lnd && cs_fin && seg_inflight == 4'd0 && !seg_valid &&
                             {3'd0, dd_done} == M) begin
                    wo_reg <= 2'd0; wo_i <= 9'd0; wo_left <= wo_wp;
                    wo_addr <= cfg_btab_addr;
                    wo_st <= WO_LO;
                end
                WO_LO, WO_HI: begin
                    if (wo_st == WO_LO) wo_lo <= wo_word; else wo_hi <= wo_word;
                    wo_left <= wo_left - 10'd1;
                    if (wo_last_i) begin wo_reg <= wo_reg + 2'd1; wo_i <= 9'd0; end
                    else wo_i <= wo_i + 9'd1;
                    wo_st <= (wo_st == WO_LO) ? WO_HI : WO_EM;
                end
                WO_EM: if (wo_can) begin
                    wo_addr <= wo_addr + 32'd8;
                    if (wo_left == 10'd0) begin
                        wo_st <= WO_BYTES; wo_b <= 5'd0;
                        wo_bp <= (wo_mp8 == 6'd0) ? 2'd2 : 2'd0;
                    end else begin
                        wo_st <= WO_LO;
                    end
                end
                WO_BYTES: if (wo_can) begin
                    wo_addr <= wo_addr + 32'd8;
                    if (wo_bp == 2'd2) begin
                        wo_st <= WO_DONE; wo_done <= 1'b1;
                    end else if ({1'b0, wo_b} == wo_mp8 - 6'd1) begin
                        wo_b <= 5'd0; wo_bp <= wo_bp + 2'd1;
                    end else begin
                        wo_b <= wo_b + 5'd1;
                    end
                end
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // op control
    // ------------------------------------------------------------------
    reg [3:0] fin_cnt;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0; done <= 1'b0; fin_cnt <= 0;
            bca <= 0; bcb <= 0; keep_lut <= 0; btab <= 0; mode <= 0; M <= 0; N <= 0; NW <= 0; ls <= 0; rs <= 0;
            rsum <= 0; noy <= 0; a_once <= 0; b_once <= 0; c_once <= 0; lnf <= 0; lnc <= 0; xbw <= 0; ls2 <= 0; rs2 <= 0;
            lnd <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy <= 1'b1; fin_cnt <= 0;
                bca <= cfg_flags[0]; bcb <= cfg_flags[1]; mode <= cfg_flags[3:2];
                keep_lut <= cfg_flags[4]; btab <= cfg_flags[5];
                rsum <= cfg_flags[6]; noy <= cfg_flags[7]; lnf <= cfg_flags[8]; lnc <= cfg_flags[9];
                ls2 <= $signed(cfg_shift2) > 0 ? cfg_shift2[5:0] : 6'd0;
                rs2 <= $signed(cfg_shift2) > 0 ? 6'd0 : (6'd0 - cfg_shift2[5:0]);
                a_once <= (cfg_a_stride == 32'd0);
                b_once <= (cfg_b_stride == 32'd0) && !cfg_flags[5];
                c_once <= cfg_flags[10] && cfg_flags[9];
                xbw    <= cfg_flags[11] && cfg_flags[9];
                lnd    <= cfg_flags[13] && cfg_flags[8];
                M <= cfg_m[11:0]; N <= cfg_n[11:0];
                NW <= (cfg_n[11:0] + 12'd3) >> 2;
                ls <= $signed(cfg_shift) > 0 ? cfg_shift[5:0] : 6'd0;
                rs <= $signed(cfg_shift) > 0 ? 6'd0 : (6'd0 - cfg_shift[5:0]);
            end else if (busy) begin
                if (cs_fin && seg_inflight == 0 && !seg_valid && wr_idle && rd_idle &&
                    rqs == RQ_DONE && !rq_valid && (!lnd || wo_done)) begin
                    fin_cnt <= fin_cnt + 4'd1;
                    if (fin_cnt == 4'd3) begin busy <= 1'b0; done <= 1'b1; end
                end else fin_cnt <= 0;
            end
        end
    end
endmodule

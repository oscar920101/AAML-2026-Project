`timescale 1ns / 1ps
// =============================================================================
// npu_rowop.v -- row-wise int8 engine: SOFTMAX and ROWSUM (op 3)
//
// Input X[r*xs + c], r < M (<= 4095), c < N (1..512; the row buffer holds
// 128 words per slot). Tables loaded from
// LUT_ADDR: E = words 0..255, S = words 256..511 (int32).
//
// mode 0 SOFTMAX (TFLM int8 softmax, bit-exact with fast_softmax.cc):
//   mx  = max_c X[r][c];  d_c = mx - X[r][c]  (0..255)
//   sum = sum_c S[d_c]                            (int32, wraps)
//   scale, nbits = GetReciprocal(sum, 12)         (gemmlowp Newton-Raphson)
//   sh  = nbits + 23    (must be <= 31: sum < 2^28, i.e. N <= 511 for S <= 2^19)
//   Y[r*ys + c] = min(RDBPOT(SRDHM(scale, E[d_c]), sh) - 128, 127)
// mode 1 ROWSUM:
//   sum = sum_c S[(uint8)X[r][c]];  int32 sum stored at Y + r*ys
// Input remap (flags[5]): every input byte x is replaced by G[(uint8)x]
//   before the row max and the buffer, for both modes. G (256 bytes) follows
//   the tables: LUT_ADDR + 2048 .. +2303, G[v] = byte (v & 3) of word v >> 2.
//   So SOFTMAX(G[X]) is computed in one pass (G: a fused elementwise chain).
//
// Per row: load (overlapped with the previous rows), SUM 4 elements/cycle,
// RECIP ~45 cycles, OUT 2 elements/cycle. Two control FSMs: the front one
// (WAIT, SUM, DRAIN, HAND) sums row r + 1 while the back one (RECIP, OUT, or
// the ROWSUM write) finishes row r, so a row costs about RECIP + OUT instead
// of SUM + RECIP + OUT. The row buffer has 4 slots (row r in slot r % 4) and
// two copies with the same writes, one read by SUM and one by OUT. The reader
// tag 7 is used for all of this engine's data (the LUT comes first, then the
// rows, in order).
// =============================================================================
module npu_rowop (
    input             clk,
    input             rst_n,
    input             start,
    output reg        done,
    input      [31:0] cfg_x_addr,
    input      [31:0] cfg_x_stride,
    input      [31:0] cfg_y_addr,
    input      [31:0] cfg_y_stride,
    input      [31:0] cfg_lut_addr,
    input      [31:0] cfg_flags,     // [0] 1 = ROWSUM, 0 = SOFTMAX; [4] keep LUT; [5] remap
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
    output reg [ 3:0] seg_nbytes,
    output reg [63:0] seg_data,
    input      [ 3:0] seg_space,
    input             wr_idle
);
    localparam TAG_R = 3'd7;

    reg        busy;
    reg        rowsum;
    reg        remap;      // input bytes go through G
    reg [11:0] M;          // rows
    reg [11:0] N;          // cols (1..512)
    reg [ 9:0] NW;         // words per row  = ceil(N/4)
    reg [ 9:0] NWm1;       // NW - 1
    reg [10:0] NP;         // pairs per row  = ceil(N/2)
    reg [ 3:0] tmask;      // valid bytes of the last word of a row

    function [7:0] byte_of; input [31:0] w; input [1:0] s;
        byte_of = w >> {s, 3'b000};
    endfunction

    // ------------------------------------------------------------------
    // request generator
    // ------------------------------------------------------------------
    localparam RQ_IDLE = 2'd0, RQ_LUT = 2'd1, RQ_ROWS = 2'd2, RQ_DONE = 2'd3;
    reg [ 1:0] rqs;
    reg [11:0] rq_row;
    reg [31:0] rq_px;
    reg [11:0] rows_done;    // rows whose buffer slot is free again
    wire       rq_fire = rq_valid && rq_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rqs <= RQ_IDLE; rq_valid <= 1'b0; rq_addr <= 0; rq_len <= 0; rq_tag <= TAG_R;
            rq_row <= 0; rq_px <= 0;
        end else begin
            if (rq_fire) rq_valid <= 1'b0;
            if (start) begin
                rq_row <= 0;
                rq_px  <= cfg_x_addr;
                rq_tag <= TAG_R;
                if (!cfg_flags[4]) begin
                    rqs <= RQ_LUT;
                    rq_valid <= 1'b1; rq_addr <= cfg_lut_addr;
                    rq_len <= cfg_flags[5] ? 20'd2304 : 20'd2048;
                end else begin
                    rqs <= RQ_ROWS;
                end
            end else begin
                case (rqs)
                    RQ_LUT: if (rq_fire) rqs <= RQ_ROWS;
                    RQ_ROWS: if (!rq_valid || rq_fire) begin
                        if (rq_row == M) begin
                            rqs <= RQ_DONE;
                        end else if ({1'b0, rq_row} < {1'b0, rows_done} + 13'd4) begin
                            rq_valid <= 1'b1;
                            rq_addr  <= rq_px;
                            rq_len   <= {8'd0, N};
                            rq_px    <= rq_px + cfg_x_stride;
                            rq_row   <= rq_row + 12'd1;
                        end
                    end
                    RQ_DONE: if (!busy) rqs <= RQ_IDLE;
                    default: ;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------
    // loader: LUT words, then row words into a 4-slot buffer; row max
    // ------------------------------------------------------------------
    reg [ 9:0] ll_i;             // LUT word: E 0..255, S 256..511, G 512..575
    reg        lut_ready;
    reg [ 9:0] ld_i;
    reg [11:0] ld_row;
    reg signed [7:0] lmax;
    reg signed [7:0] rmax [0:3];

    // E: 2 copies (OUT lanes), S: 4 copies (SUM lanes)
    (* ram_style = "distributed" *) reg [31:0] lut_e0 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_e1 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_s0 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_s1 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_s2 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_s3 [0:255];
    wire lut_we = rd_valid && rd_tag == TAG_R && !lut_ready && busy;
    // G: one 64-word copy per byte lane of the remap stage
    (* ram_style = "distributed" *) reg [31:0] lut_g0 [0:63];
    (* ram_style = "distributed" *) reg [31:0] lut_g1 [0:63];
    (* ram_style = "distributed" *) reg [31:0] lut_g2 [0:63];
    (* ram_style = "distributed" *) reg [31:0] lut_g3 [0:63];
    always @(posedge clk) begin
        if (lut_we && ll_i[9]) begin
            lut_g0[ll_i[5:0]] <= rd_data; lut_g1[ll_i[5:0]] <= rd_data;
            lut_g2[ll_i[5:0]] <= rd_data; lut_g3[ll_i[5:0]] <= rd_data;
        end
    end
    always @(posedge clk) begin
        if (lut_we && !ll_i[9]) begin
            if (!ll_i[8]) begin
                lut_e0[ll_i[7:0]] <= rd_data; lut_e1[ll_i[7:0]] <= rd_data;
            end else begin
                lut_s0[ll_i[7:0]] <= rd_data; lut_s1[ll_i[7:0]] <= rd_data;
                lut_s2[ll_i[7:0]] <= rd_data; lut_s3[ll_i[7:0]] <= rd_data;
            end
        end
    end

    reg        buf_we;
    reg [ 8:0] buf_wa;
    reg [31:0] buf_wd;
    wire [31:0] buf_rd_s, buf_rd_o;   // read by SUM (front) / by OUT (back)
    wire [ 8:0] buf_ra_s, buf_ra_o;
    // 4 slots x 128 words (N <= 512): slot bits and word bits [6:0]. Two
    // copies with the same writes, so SUM and OUT read at the same time.
    npu_sdp_ram #(.DEPTH(512), .AW(9)) u_buf (
        .clk(clk), .we({4{buf_we}}), .waddr(buf_wa), .wdata(buf_wd),
        .raddr(buf_ra_s), .rdata(buf_rd_s));
    npu_sdp_ram #(.DEPTH(512), .AW(9)) u_bufo (
        .clk(clk), .we({4{buf_we}}), .waddr(buf_wa), .wdata(buf_wd),
        .raddr(buf_ra_o), .rdata(buf_rd_o));

    // Row max, two pipeline stages (timing):
    //   stage 1: max of the valid bytes of an incoming row word -> lw_max
    //   stage 2: running max of the row (lmax); at the row's last word it goes
    //            to rmax[slot].
    // rmax is written one cycle after the row counter moves, together with the
    // buffer write, so it is ready when ld_row_d (below) announces the row.
    // The max of all four bytes and the max of the bytes in tmask (the row's
    // last word) are both computed, and ld_last only picks one at the end
    // (timing, 100 MHz: the ld_i == NWm1 compare used to mask the bytes in
    // front of the compare tree).
    // Remap stage: row words are registered once (through G when remap is
    // set) before the loader and the row max see them. LUT words do not pass
    // through it, and G is complete before the first row word arrives (the
    // tables come first in the same stream).
    function [7:0] g_byte; input [31:0] w; input [1:0] s;
        g_byte = w >> {s, 3'b000};
    endfunction
    wire [31:0] g_map = {g_byte(lut_g3[rd_data[31:26]], rd_data[25:24]),
                         g_byte(lut_g2[rd_data[23:18]], rd_data[17:16]),
                         g_byte(lut_g1[rd_data[15:10]], rd_data[ 9: 8]),
                         g_byte(lut_g0[rd_data[ 7: 2]], rd_data[ 1: 0])};
    reg        rv_v;     // rv_d holds a row word
    reg [31:0] rv_d;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rv_v <= 1'b0;
        else        rv_v <= rd_valid && rd_tag == TAG_R && busy && lut_ready && !start;
    end
    always @(posedge clk) rv_d <= remap ? g_map : rd_data;

    wire        ld_last = (ld_i == NWm1);   // NWm1 = NW - 1, registered (timing)
    wire signed [7:0] lb0 = rv_d[ 7: 0];
    wire signed [7:0] lb1 = rv_d[15: 8];
    wire signed [7:0] lb2 = rv_d[23:16];
    wire signed [7:0] lb3 = rv_d[31:24];
    wire signed [7:0] tb1 = tmask[1] ? lb1 : 8'sh80;
    wire signed [7:0] tb2 = tmask[2] ? lb2 : 8'sh80;
    wire signed [7:0] tb3 = tmask[3] ? lb3 : 8'sh80;
    wire signed [7:0] lm01 = (lb0 > lb1) ? lb0 : lb1;
    wire signed [7:0] lm23 = (lb2 > lb3) ? lb2 : lb3;
    wire signed [7:0] tm01 = (lb0 > tb1) ? lb0 : tb1;
    wire signed [7:0] tm23 = (tb2 > tb3) ? tb2 : tb3;
    wire signed [7:0] lmw_all  = (lm01 > lm23) ? lm01 : lm23;
    wire signed [7:0] lmw_tail = (tm01 > tm23) ? tm01 : tm23;
    wire signed [7:0] lmw  = ld_last ? lmw_tail : lmw_all;

    reg               lw_v;       // stage 1 holds a row word
    reg               lw_first;   // ...that is the row's first word
    reg               lw_last;    // ...that is the row's last word
    reg        [1:0] lw_slot;    // ...of buffer slot ld_row[1:0]
    reg  signed [7:0] lw_max;     // max of its valid bytes
    wire signed [7:0] lcur = (lw_first || lw_max > lmax) ? lw_max : lmax;
    wire              ld_word = rv_v && !start;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lw_v <= 1'b0; lw_first <= 1'b0; lw_last <= 1'b0; lw_slot <= 2'd0; lw_max <= 0;
            lmax <= 0; rmax[0] <= 0; rmax[1] <= 0; rmax[2] <= 0; rmax[3] <= 0;
        end else begin
            lw_v     <= ld_word;
            lw_first <= (ld_i == 10'd0);
            lw_last  <= ld_last;
            lw_slot  <= ld_row[1:0];
            lw_max   <= lmw;
            if (lw_v) begin
                if (lw_last) rmax[lw_slot] <= lcur;
                else         lmax <= lcur;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ll_i <= 0; lut_ready <= 1'b0; ld_i <= 0; ld_row <= 0;
            buf_we <= 1'b0; buf_wa <= 0; buf_wd <= 0;
        end else begin
            buf_we <= 1'b0;
            if (start) begin
                ll_i <= 0; ld_i <= 0; ld_row <= 0;
                lut_ready <= cfg_flags[4];
            end else begin
                if (lut_we) begin
                    ll_i <= ll_i + 10'd1;
                    if (ll_i == (remap ? 10'd575 : 10'd511)) lut_ready <= 1'b1;
                end
                if (ld_word) begin
                    buf_we <= 1'b1;
                    buf_wa <= {ld_row[1:0], ld_i[6:0]};
                    buf_wd <= rv_d;
                    if (ld_last) begin
                        ld_i <= 0;
                        ld_row <= ld_row + 12'd1;
                    end else begin
                        ld_i <= ld_i + 10'd1;
                    end
                end
            end
        end
    end

    // the buffer write lands one cycle after the row counter moves
    reg [11:0] ld_row_d;
    reg        lut_ready_d;
    always @(posedge clk) begin
        ld_row_d    <= start ? 12'd0 : ld_row;
        lut_ready_d <= start ? 1'b0 : lut_ready;
    end

    // ------------------------------------------------------------------
    // compute control: front FSM (fst) sums a row, back FSM (bst) finishes
    // the previous one. Invariants: the front is at most one row ahead of the
    // back (it waits in F_HAND until the back takes its sum), and the two
    // rows are in different buffer slots (f_row[1:0] != cs_row[1:0]).
    // ------------------------------------------------------------------
    localparam F_IDLE = 3'd0, F_WAIT = 3'd1, F_SUM = 3'd2, F_DRAIN = 3'd3, F_HAND = 3'd4;
    localparam B_IDLE = 3'd0, B_RSW = 3'd4, B_OUT = 3'd6;
    reg [ 2:0] fst;           // front state
    reg [11:0] f_row;         // front row
    reg [ 2:0] bst;           // back state
    reg        cs_fin;
    reg [11:0] cs_row;        // back row
    reg [31:0] cs_rowaddr;
    reg [ 9:0] cs_w;          // SUM word index
    reg [10:0] cs_p;          // OUT pair index
    reg signed [7:0] mx_s;    // row max of the front row (SUM)
    reg signed [7:0] mx_b;    // row max of the back row (OUT)
    reg [31:0] acc;           // row sum (front)
    reg [31:0] b_acc;         // row sum handed to the back (RECIP, ROWSUM)
    reg [ 3:0] seg_inflight;

    // SUM pipeline valid flags
    reg        su1_v, su2_v, su3_v, su4_v;
    // OUT pipeline valid flags (o1..o9)
    reg [ 9:1] ov;
    wire out_pipe_busy  = |ov;
    // RECIP (mid FSM) and OUT (back FSM) share lane 0's multiplier one
    // cycle at a time: RECIP raises r_req for one cycle, OUT issues no pair
    // in that cycle, and two cycles later (when that missing pair would have
    // reached o3) RECIP's operands go into o3 instead. Its product is in q0
    // seven cycles after r_req.

    // mid FSM (RECIP of the row after the back's)
    localparam M_IDLE = 2'd0, M_RECIP = 2'd1, M_FULL = 2'd2;
    reg [ 1:0] mst;
    reg [31:0] m_acc;         // row sum of the mid row
    reg signed [7:0] mx_m;    // row max of the mid row
    reg [31:0] m_scale;       // RECIP result of the mid row
    reg [ 5:0] m_sh;
    // recip state
    reg [ 1:0] r_step;        // 0: x0, 1: t, 2: v
    reg [ 1:0] r_it;
    reg [ 2:0] r_wait;
    reg [ 1:0] r_ph;          // 0: wait for q0, 1: use it, 2: final scale
    reg [31:0] r_q, r_qs;     // q0 and sat_shl(q0, 2), registered
    reg        r_req;         // RECIP takes lane 0 two cycles from now
    reg        rp1, rp2;      // r_req delayed: rp2 = operands go into o3
    reg        r_started;
    reg [31:0] r_hs, r_x, r_u;
    reg [31:0] scale;         // back row's scale and sh (copied into each OUT entry)
    reg [ 5:0] sh;
    reg [ 5:0] sh_n;          // sh of the row in RECIP
    reg [31:0] r_a, r_b;      // operands for the shared multiplier

    wire row_ready   = (ld_row_d > f_row) && lut_ready_d;
    wire sum_issue   = (fst == F_SUM);
    wire sum_last    = (cs_w == NWm1);
    wire su_busy     = su1_v || su2_v || su3_v || su4_v;
    wire hand        = (fst == F_HAND) && (mst == M_IDLE);
    wire take        = (bst == B_IDLE) && (mst == M_FULL) && !cs_fin;
    wire o_seg_start = (cs_p[1:0] == 2'd0);
    wire out_issue   = (bst == B_OUT) && !r_req &&
                       (!o_seg_start || ({1'b0, seg_inflight} < {1'b0, seg_space}));
    wire out_last    = (cs_p == NP - 11'd1);
    wire rs_push     = (bst == B_RSW) && ({1'b0, seg_inflight} < {1'b0, seg_space});

    assign buf_ra_s = {f_row[1:0], cs_w[6:0]};
    assign buf_ra_o = {cs_row[1:0], cs_p[7:1]};

    // shared multiplier result (registered SRDHM), see below
    reg  [31:0] q0;

    function [4:0] clz32; input [31:0] v; integer j; reg found;
        begin
            clz32 = 5'd31; found = 1'b0;
            for (j = 31; j >= 0; j = j - 1)
                if (!found && v[j]) begin clz32 = 31 - j; found = 1'b1; end
        end
    endfunction
    // gemmlowp SaturatingRoundingMultiplyByPOT<E> for E = 1, 2
    function [31:0] sat_shl; input [31:0] v; input [1:0] e;
        reg signed [31:0] thr;
        begin
            thr = (32'sd1 <<< (31 - e)) - 32'sd1;
            if ($signed(v) > thr)       sat_shl = 32'h7FFFFFFF;
            else if ($signed(v) < -thr) sat_shl = 32'h80000000;
            else                        sat_shl = v << e;
        end
    endfunction

    // front FSM
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fst <= F_IDLE; f_row <= 0; cs_w <= 0; mx_s <= 0;
        end else if (start) begin
            fst <= (cfg_m[11:0] == 12'd0) ? F_IDLE : F_WAIT;
            f_row <= 0;
        end else begin
            case (fst)
                F_WAIT: if (row_ready) begin
                    mx_s <= rmax[f_row[1:0]];
                    cs_w <= 0;
                    fst  <= F_SUM;
                end
                F_SUM: begin
                    cs_w <= cs_w + 10'd1;
                    if (sum_last) fst <= F_DRAIN;
                end
                F_DRAIN: if (!su_busy) fst <= F_HAND;
                F_HAND: if (hand) begin
                    if (f_row == M - 12'd1) fst <= F_IDLE;
                    else begin f_row <= f_row + 12'd1; fst <= F_WAIT; end
                end
                default: ;
            endcase
        end
    end

    // mid FSM (RECIP) and back FSM (OUT / ROWSUM write)
    reg [4:0] r_clz;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bst <= B_IDLE; cs_fin <= 1'b0; cs_row <= 0; cs_rowaddr <= 0; cs_p <= 0;
            mx_b <= 0; b_acc <= 0; rows_done <= 0;
            mst <= M_IDLE; m_acc <= 0; mx_m <= 0; m_scale <= 0; m_sh <= 0;
            r_step <= 0; r_it <= 0; r_wait <= 0; r_ph <= 0; r_q <= 0; r_qs <= 0; r_req <= 1'b0; rp1 <= 1'b0; rp2 <= 1'b0;
            r_started <= 1'b0;
            r_hs <= 0; r_x <= 0; r_u <= 0; scale <= 0; sh <= 0; sh_n <= 0;
            r_a <= 0; r_b <= 0; r_clz <= 0;
        end else begin
            r_req <= 1'b0;
            rp1 <= r_req;
            rp2 <= rp1;
            if (start) begin
                bst <= B_IDLE;
                mst <= M_IDLE;
                cs_fin <= (cfg_m[11:0] == 12'd0);
                cs_row <= 0; rows_done <= 0; cs_rowaddr <= cfg_y_addr;
            end else begin
                // ---- mid ----
                case (mst)
                    M_IDLE: if (hand) begin
                        m_acc <= acc;
                        mx_m  <= mx_s;
                        if (rowsum) mst <= M_FULL;
                        else begin
                            mst <= M_RECIP;
                            r_started <= 1'b0;
                            r_clz <= clz32(acc);
                        end
                    end
                    M_RECIP: begin
                        if (!r_started) begin
                            // half_denominator = (sum << clz) >> 1 ; issue SRDHM(hs, -32/17)
                            r_started <= 1'b1;
                            r_hs   <= (m_acc << r_clz) >> 1;
                            sh_n   <= 6'd35 - {1'b0, r_clz};
                            r_a    <= (m_acc << r_clz) >> 1;
                            r_b    <= 32'hC3C3C3C4;      // -1010580540
                            r_req  <= 1'b1;
                            r_step <= 2'd0; r_it <= 0; r_wait <= 3'd7; r_ph <= 2'd0;
                        end else if (r_wait != 3'd0) begin
                            r_wait <= r_wait - 3'd1;
                        end else if (r_ph == 2'd0) begin
                            // q0 holds RECIP's product only in this cycle
                            // (timing: the adds and saturations below use
                            // these registers one cycle later)
                            r_q  <= q0;
                            r_qs <= sat_shl(q0, 2'd2);
                            r_ph <= 2'd1;
                        end else if (r_ph == 2'd2) begin
                            m_scale <= sat_shl(r_x, 2'd1);
                            m_sh    <= sh_n;
                            mst     <= M_FULL;
                        end else begin
                            r_ph <= 2'd0;
                            case (r_step)
                                2'd0: begin   // x = 48/17 + hs * (-32/17)
                                    r_x <= 32'd1515870810 + r_q;
                                    r_a <= r_hs; r_b <= 32'd1515870810 + r_q;
                                    r_req <= 1'b1; r_wait <= 3'd7; r_step <= 2'd1;
                                end
                                2'd1: begin   // u = 1 - hs * x
                                    r_u <= 32'h20000000 - r_q;
                                    r_a <= r_x; r_b <= 32'h20000000 - r_q;
                                    r_req <= 1'b1; r_wait <= 3'd7; r_step <= 2'd2;
                                end
                                default: begin   // x += Rescale<2>(x * u)
                                    r_x <= r_x + r_qs;
                                    if (r_it == 2'd2) begin
                                        r_ph <= 2'd2;   // scale = Rescale<1>(x) next
                                    end else begin
                                        r_it <= r_it + 2'd1;
                                        r_a <= r_hs; r_b <= r_x + r_qs;
                                        r_req <= 1'b1; r_wait <= 3'd7; r_step <= 2'd1;
                                    end
                                end
                            endcase
                        end
                    end
                    default: ;   // M_FULL: until the back takes the row
                endcase
                if (take) mst <= M_IDLE;   // (take needs M_FULL: no case above fires)
                // ---- back ----
                case (bst)
                    B_IDLE: if (take) begin
                        b_acc <= m_acc;
                        mx_b  <= mx_m;
                        scale <= m_scale;
                        sh    <= m_sh;
                        cs_p  <= 0;
                        bst   <= rowsum ? B_RSW : B_OUT;
                    end
                    B_RSW: if (rs_push) begin
                        rows_done  <= rows_done + 12'd1;
                        cs_row     <= cs_row + 12'd1;
                        cs_rowaddr <= cs_rowaddr + cfg_y_stride;
                        if (cs_row == M - 12'd1) cs_fin <= 1'b1;
                        bst <= B_IDLE;
                    end
                    B_OUT: if (out_issue) begin
                        cs_p <= cs_p + 11'd1;
                        if (out_last) begin
                            rows_done  <= rows_done + 12'd1;
                            cs_row     <= cs_row + 12'd1;
                            cs_rowaddr <= cs_rowaddr + cfg_y_stride;
                            if (cs_row == M - 12'd1) cs_fin <= 1'b1;
                            bst <= B_IDLE;
                        end
                    end
                    default: ;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------
    // SUM pipeline: word -> 4 indices -> 4 S values -> adder tree -> acc
    // ------------------------------------------------------------------
    reg [ 3:0] su1_m;
    reg [ 7:0] su2_i0, su2_i1, su2_i2, su2_i3;
    reg [ 3:0] su2_m;
    reg [31:0] su3_s0, su3_s1, su3_s2, su3_s3;
    reg [31:0] su4_a, su4_b;
    always @(posedge clk) begin
        su1_v <= sum_issue && !start;
        su1_m <= sum_last ? tmask : 4'hF;

        su2_v  <= su1_v; su2_m <= su1_m;
        su2_i0 <= rowsum ? byte_of(buf_rd_s, 2'd0) : mx_s - byte_of(buf_rd_s, 2'd0);
        su2_i1 <= rowsum ? byte_of(buf_rd_s, 2'd1) : mx_s - byte_of(buf_rd_s, 2'd1);
        su2_i2 <= rowsum ? byte_of(buf_rd_s, 2'd2) : mx_s - byte_of(buf_rd_s, 2'd2);
        su2_i3 <= rowsum ? byte_of(buf_rd_s, 2'd3) : mx_s - byte_of(buf_rd_s, 2'd3);

        su3_v  <= su2_v;
        su3_s0 <= su2_m[0] ? lut_s0[su2_i0] : 32'd0;
        su3_s1 <= su2_m[1] ? lut_s1[su2_i1] : 32'd0;
        su3_s2 <= su2_m[2] ? lut_s2[su2_i2] : 32'd0;
        su3_s3 <= su2_m[3] ? lut_s3[su2_i3] : 32'd0;

        su4_v <= su3_v;
        su4_a <= su3_s0 + su3_s1;
        su4_b <= su3_s2 + su3_s3;

        if (fst == F_WAIT) acc <= 32'd0;
        else if (su4_v)    acc <= acc + su4_a + su4_b;
    end

    // ------------------------------------------------------------------
    // OUT pipeline (2 lanes). Lane 0's multiplier is shared with RECIP.
    //   o1 RAM data   o2 d index   o3 operands (E[d], scale)   o4 product
    //   o5 product    o6 nudged    o7 SRDHM    o8 RDBPOT parts  o9 int8
    // ------------------------------------------------------------------
    reg        o1_v2, o1_end, o1_half;   reg [2:0] o1_pos;
    reg [ 4:0] osh [1:7];                // the entry's sh (see below)
    reg [ 7:0] o2_d0, o2_d1;
    reg [ 4:0] otag [2:9];               // {v2, end, pos[2:0]}
    reg signed [31:0] m0_a, m0_b, m1_a, m1_b;
    reg        m0_ovf, m0_ovf4, m0_ovf5, m0_ovf6;
    reg signed [63:0] m0_p4, m0_p5, m1_p4, m1_p5;
    reg signed [63:0] m0_n6, m1_n6;
    reg [31:0] q1;
    reg [31:0] o8_r0, o8_r1, o8_rem0, o8_rem1, o8_thr;
    reg [ 7:0] o9_y0, o9_y1;
    integer k;

    wire signed [63:0] m0_adj = m0_n6 + (m0_n6[63] ? 64'sh7FFFFFFF : 64'sd0);
    wire signed [63:0] m1_adj = m1_n6 + (m1_n6[63] ? 64'sh7FFFFFFF : 64'sd0);
    wire [31:0] mask_sh = (32'd1 << osh[7]) - 32'd1;
    wire signed [31:0] o8_y0 = $signed(o8_r0) + ((o8_rem0 > o8_thr) ? 32'sd1 : 32'sd0) - 32'sd128;
    wire signed [31:0] o8_y1 = $signed(o8_r1) + ((o8_rem1 > o8_thr) ? 32'sd1 : 32'sd0) - 32'sd128;

    // the back row's mx_b / scale / sh travel with each OUT entry, so the back
    // may take the next row while this row's entries are still in the pipe
    reg signed [7:0] o1_mx;
    reg [31:0] o1_sc, o2_sc;
    always @(posedge clk) begin
        ov[1]   <= out_issue && !start;
        o1_mx   <= mx_b;
        o1_sc   <= scale;
        osh[1]  <= sh[4:0];
        o2_sc   <= o1_sc;
        o1_v2   <= (cs_p == NP - 11'd1) ? (N[0] == 1'b0) : 1'b1;
        o1_end  <= (cs_p[1:0] == 2'd3) || out_last;
        o1_pos  <= {cs_p[1:0], 1'b0};
        o1_half <= cs_p[0];

        ov[2]   <= ov[1];
        otag[2] <= {o1_v2, o1_end, o1_pos};
        o2_d0   <= o1_mx - byte_of(buf_rd_o, {o1_half, 1'b0});
        o2_d1   <= o1_mx - byte_of(buf_rd_o, {o1_half, 1'b1});

        // o3: multiplier operands (RECIP borrows lane 0 when rp2: no OUT
        // entry is in o2 then, see out_issue)
        if (rp2) begin
            m0_a <= r_a; m0_b <= r_b;
            m0_ovf <= (r_a == 32'h80000000) && (r_b == 32'h80000000);
        end else begin
            m0_a <= lut_e0[o2_d0]; m0_b <= o2_sc;
            m0_ovf <= 1'b0;
        end
        m1_a <= lut_e1[o2_d1]; m1_b <= o2_sc;
        // o4, o5: product
        m0_p4 <= m0_a * m0_b;  m1_p4 <= m1_a * m1_b;  m0_ovf4 <= m0_ovf;
        m0_p5 <= m0_p4;        m1_p5 <= m1_p4;        m0_ovf5 <= m0_ovf4;
        // o6: nudge
        m0_n6 <= m0_p5 + (m0_p5[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
        m1_n6 <= m1_p5 + (m1_p5[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
        m0_ovf6 <= m0_ovf5;
        // o7: SRDHM (truncating division by 2^31)
        q0 <= m0_ovf6 ? 32'h7FFFFFFF : m0_adj[62:31];
        q1 <= m1_adj[62:31];
        // o8: RDBPOT parts (values are >= 0 in OUT)
        o8_r0 <= q0 >> osh[7];    o8_rem0 <= q0 & mask_sh;
        o8_r1 <= q1 >> osh[7];    o8_rem1 <= q1 & mask_sh;
        o8_thr <= mask_sh >> 1;
        // o9: round, -128, clamp to 127
        o9_y0 <= (o8_y0 > 32'sd127) ? 8'd127 : o8_y0[7:0];
        o9_y1 <= (o8_y1 > 32'sd127) ? 8'd127 : o8_y1[7:0];

        for (k = 3; k <= 9; k = k + 1) begin
            ov[k]   <= ov[k-1];
            otag[k] <= otag[k-1];
        end
        for (k = 2; k <= 7; k = k + 1) osh[k] <= osh[k-1];
    end

    // segment metadata queue: pushed at segment start
    reg [31:0] mq_addr [0:7];
    reg [ 2:0] mq_wp, mq_rp;
    always @(posedge clk)
        if (out_issue && o_seg_start) mq_addr[mq_wp] <= cs_rowaddr + {20'd0, cs_p, 1'b0};

    // collector (o9 values, tag aligned with ov[9])
    reg [63:0] col;
    wire [4:0]  q_tag = otag[9];
    wire [2:0]  q_pos = q_tag[2:0];
    wire        q_end = q_tag[3];
    wire        q_v2  = q_tag[4];
    wire [63:0] col_next = (col & ~(64'hFFFF << {q_pos, 3'b000})) |
                           ({48'd0, (q_v2 ? o9_y1 : 8'd0), o9_y0} << {q_pos, 3'b000});
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col <= 0; mq_wp <= 0; mq_rp <= 0; seg_inflight <= 0;
            seg_valid <= 1'b0; seg_addr <= 0; seg_nbytes <= 0; seg_data <= 0;
        end else begin
            seg_valid <= 1'b0;
            seg_inflight <= seg_inflight + (((out_issue && o_seg_start) || rs_push) ? 4'd1 : 4'd0)
                                         - (seg_valid ? 4'd1 : 4'd0);
            if (out_issue && o_seg_start) mq_wp <= mq_wp + 3'd1;
            if (start) begin mq_wp <= 0; mq_rp <= 0; end
            if (rs_push) begin
                seg_valid  <= 1'b1;
                seg_addr   <= cs_rowaddr;
                seg_nbytes <= 4'd4;
                seg_data   <= {32'd0, b_acc};
            end else if (ov[9]) begin
                col <= col_next;
                if (q_end) begin
                    seg_valid  <= 1'b1;
                    seg_addr   <= mq_addr[mq_rp];
                    seg_nbytes <= {1'b0, q_pos} + (q_v2 ? 4'd2 : 4'd1);
                    seg_data   <= col_next;
                    mq_rp <= mq_rp + 3'd1;
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // op control
    // ------------------------------------------------------------------
    reg [3:0] fin_cnt;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0; done <= 1'b0; fin_cnt <= 0;
            rowsum <= 0; remap <= 0; M <= 0; N <= 0; NW <= 0; NWm1 <= 0; NP <= 0; tmask <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy <= 1'b1; fin_cnt <= 0;
                rowsum <= cfg_flags[0];
                remap  <= cfg_flags[5];
                M  <= cfg_m[11:0];
                N  <= cfg_n[11:0];
                NW <= (cfg_n[11:0] + 12'd3) >> 2;
                NWm1 <= ((cfg_n[11:0] + 12'd3) >> 2) - 12'd1;
                NP <= (cfg_n[11:0] + 12'd1) >> 1;
                case (cfg_n[1:0])
                    2'd1: tmask <= 4'b0001;
                    2'd2: tmask <= 4'b0011;
                    2'd3: tmask <= 4'b0111;
                    default: tmask <= 4'b1111;
                endcase
            end else if (busy) begin
                if (cs_fin && !out_pipe_busy && seg_inflight == 0 && !seg_valid && wr_idle &&
                    rd_idle && rqs == RQ_DONE && !rq_valid) begin
                    fin_cnt <= fin_cnt + 4'd1;
                    if (fin_cnt == 4'd3) begin busy <= 1'b0; done <= 1'b1; end
                end else fin_cnt <= 0;
            end
        end
    end
endmodule

`timescale 1ns / 1ps
// =============================================================================
// npu_gemm.v -- int8 GEMM engine with TFLM-exact requantization
//
//   Y[t, n] = clamp(MBQM(sum_k (X[t,k]+xo)(W(n,k)+wo) + bias[n]) + zp)
//
// Array: R=25 rows (tokens) x C=8 DSP columns = 200 DSPs.
// Two modes, chosen per op:
//   packed (w_off == 0, W not transposed; every FULLY_CONNECTED): each DSP
//     computes two output channels, so a group has GW=16 channels. DSP j of
//     a group gets lo = W(16g+2j, k), hi = W(16g+2j+1, k) and accumulates
//     p = sum (hi*2^16 + lo) * x = HI*2^16 + LO (pre-adder, see npu_mac2).
//     |lo*x| <= 128*255 < 2^15, so every time the low 16-bit field of p
//     wraps, its bit 15 flips in the direction opposite to the product's
//     sign; a 12-bit counter c tracks those wraps. Then exactly
//       LO = c*2^16 + p[15:0],   HI = p[43:16] - c.
//   plain: one channel per DSP (hi = 0), GW=8 channels, as before.
// X_KEEP (flags[2]): X is not read; the X banks still hold the previous
//   GEMM's X, which the driver guarantees has the same M, K and contents
//   (consecutive FULLY_CONNECTEDs on one input, e.g. Q / K / V), or that
//   the LayerNorm engine wrote there (ext_xb_*).
// X_REGB (flags[3], only with X_KEEP): X is read from region B of the X
//   banks (words 3072.., where the LayerNorm engine wrote it) instead
//   of region A (words 0..2559, where X loads go).
// Y_XBANK (flags[4], only with X_REGB, packed mode): every segment of Y also
//   goes into region A in the layout a GEMM with M = M, K = N loads (row t in
//   bank t % 25 at (t / 25) * ceil(N/4) + n / 4), so a following GEMM on
//   X = Y can use X_KEEP (FFN 1 -> FFN 2). Y is still written as usual.
//   The driver uses it only when ceil(M/25) * ceil(N/4) <= 2560.
// Y_XBANK_B (flags[7], packed mode, not with X_REGB): the same into region B
//   (ceil(M/25) * ceil(N/4) <= 1024), for the LayerNorm engine (npu_ln.v).
// SPARSE (flags[6], packed mode, only with X_KEEP after a Y_XBANK GEMM whose
//   Y is this X, and with x_off = -zp of that GEMM): columns k whose X is the
//   zero point in all 25 rows of a pass are skipped, and only the W columns
//   some pass uses are loaded (npu_sparse.v). W then has another layout:
//   byte (g * W_STRIDE) + 16 * k + c = W(16g + c, k), N a multiple of 16.
//   Tiles take one cycle per used k (at least 25).
// REF (flags[13], packed mode, only with X_REGB after a LayerNorm launch with
//   its REF flag): x_off is replaced by -ref[k], ref being the reference row
//   that launch loaded, and columns k with x = ref[k] in all 25 rows of a pass
//   are not issued. The driver's bias then includes sum_k (ref[k] + xo) W(n,k),
//   so Y is the same for any reference row. K a multiple of 16, <= 512.
// P_OUTER (flags[5], only plain mode without bias or X_KEEP; ignored
//   otherwise; the driver also needs N <= 128 and NG * KW <= 1024):
//   W is loaded first and kept whole (group g at g*KW, as in trans mode),
//   then X; tile (p, g) starts once W and X pass p are in, so X passes 1..4
//   load while pass 0 computes. Order: for pass p { for group g { tile } }.
//   The requantized segments go into a pass buffer (the two bias banks as
//   1024 x 64 bit, entry {p[0], r, g}; free since there is no bias), and an
//   emitter reads each finished row back in order (t, g) and re-cuts the
//   bytes into aligned 8-byte segments (packer), which the writer merges into
//   whole 32-byte lines. Y bytes and values are the same as without it.
// NO_Y (flags[14], packed mode): Y is not written to memory, only to the X
//   banks (Y_XBANK / Y_XBANK_B) and into the Y_SUM row, which still goes out.
//   For a Y that is only read there: its 8..16-byte writes in between slow
//   the W read stream down.
// Y_SUM (flags[8], packed mode only): one more output row per op,
//     YS[n] = clamp8(MBQM((sum_t Y[t,n]) << flags[10:9] + ys_add, ys_mult, ys_shift) + ys_zp),
//   the product of Y with a constant row (a uniform attention's context). The
//   drain adds each group's requantized rows up (two 8-entry accumulators);
//   after the group's last row they go through the same requant lanes with the
//   second parameter set, to ys_addr + n. ys_add already holds the shift.
// ACC_BIAS (flags[11], packed, M = 1): no Y; bias[n] in the bias banks becomes
//   bias[n] + sum_k ... instead. BIAS_KEEP (flags[12], with flags[0]): the
//   bias is not loaded, the banks still hold the one of the ACC_BIAS op(s)
//   before. A product whose X columns are partly the same in every row is
//   done as one row over those columns, then all rows over the others.
// y_min / y_max: the smallest and largest Y the op wrote (all modes; STATUS).
// One "tile" = 25 rows x GW channels, K cycles (one k per cycle).
// Order: for group g (GW channels) { for pass p (25 rows) { tile } }.
//
// Buffers
//   X  : 25 banks (bank r = token t%25), slot j = t/25 at j*KW (KW = ceil(K/4));
//        region A from word 0, region B from word 3072 (npu_xbank)
//   W  : 16 banks; channel n%16 of the group in bank n%16 (packed), or
//        channel n%8 in bank 2*(n%8) (plain; odd banks unused)
//          normal : group g at (g%2)*512, double-buffered, streamed per group
//          trans  : group g at g*KW, whole matrix loaded up front (plain only)
//   B  : bias, 2 banks (n%2), 1024 deep each (N <= 2048)
//
// Systolic skew: W values flow down the rows with one register per row; row r
// reads its X bank r cycles later, so rows finish on consecutive cycles. Each
// finished row (8 x {c, p}) goes into a 64-deep drain FIFO, then through two
// requant lanes (2 channels/cycle) and out to the AXI writer as 8-byte
// segments (one per row in plain mode, up to two in packed mode).
// =============================================================================
module npu_gemm (
    input             clk,
    input             rst_n,
    input             start,
    output reg        done,          // 1-cycle pulse when the op has finished
    // configuration (stable during the op)
    input      [31:0] cfg_x_addr,
    input      [31:0] cfg_x_stride,
    input      [31:0] cfg_w_addr,
    input      [31:0] cfg_w_stride,
    input      [31:0] cfg_y_addr,
    input      [31:0] cfg_y_stride,
    input      [31:0] cfg_b_addr,
    input      [31:0] cfg_flags,
    input      [31:0] cfg_m,
    input      [31:0] cfg_k,
    input      [31:0] cfg_n,
    input      [31:0] cfg_x_off,
    input      [31:0] cfg_w_off,
    input      [31:0] cfg_mult,
    input      [31:0] cfg_shift,
    input      [31:0] cfg_zp,
    input      [31:0] cfg_act_min,
    input      [31:0] cfg_act_max,
    input      [ 3:0] cfg_gap,       // SPARSE run list: longest hole loaded
    input      [31:0] cfg_ys_addr,   // Y_SUM
    input      [31:0] cfg_ys_add,
    input      [31:0] cfg_ys_mult,
    input      [31:0] cfg_ys_shift,
    input      [31:0] cfg_ys_zp,
    output reg signed [7:0] y_min,   // of the op's Y, valid once it is done
    output reg signed [7:0] y_max,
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
    // X bank writes and reads by the LayerNorm engine (only while the GEMM is
    // idle). A read (bank, word) enters every cycle at most; its data comes
    // back in order, a fixed 27 cycles later (see "X bank reads" below).
    input             ext_xb_v,
    input      [ 4:0] ext_xb_bank,
    input      [11:0] ext_xb_wa,
    input      [31:0] ext_xb_wd,
    input      [ 6:0] ext_xb_w,      // word in the row, pass, first row of the pass
    input      [ 2:0] ext_xb_p,
    input             ext_xb_r0,
    input             ext_xb_ref,    // compare it with the reference row
    input             ref_we,        // reference row load
    input      [ 6:0] ref_a,
    input      [31:0] ref_d,
    input             ext_rd_v,
    input      [ 4:0] ext_rd_bank,
    input      [11:0] ext_rd_ra,
    output            ext_rq_v,
    output     [31:0] ext_rq
);
    localparam R = 25;
    localparam C = 8;             // DSP columns
    localparam NB = 16;           // W banks
    localparam CW = 56;           // captured bits per DSP: {c[11:0], p[43:0]}
    localparam FD = 64;           // drain FIFO depth (rows)

    localparam TAG_B = 3'd0, TAG_X = 3'd1, TAG_W = 3'd2, TAG_WT = 3'd3;

    // ------------------------------------------------------------------
    // op setup
    // ------------------------------------------------------------------
    reg        busy;
    reg        has_bias, wtrans;
    reg        pk;         // packed mode (two channels per DSP)
    reg [ 6:0] M;          // 1..125
    reg [11:0] K;          // 25..2048
    reg [12:0] N;          // 1..2048
    reg [ 9:0] KW;         // ceil(K/4)  (<= 512)
    reg [ 9:0] NG;         // ceil(N/GW) (<= 512)
    reg [10:0] NWT;        // ceil(N/4)  words per transposed W row
    reg [ 2:0] NP;         // ceil(M/25) (1..5)
    reg [ 4:0] GW;         // channels per group (8 or 16)
    reg [ 4:0] last_nc;    // channels in the last group (1..GW)
    reg [ 5:0] ls, rs;
    reg [ 8:0] xo, wo;     // offsets (9-bit signed)
    reg        xrb;        // X_REGB: X from region B
    reg        yxb;        // Y_XBANK: Y also into region A
    reg        yxc;        // Y_XBANK or Y_XBANK_B: Y also into the X banks
    reg [11:0] yx0;        // ... from this word on
    reg        sp;         // SPARSE
    reg        rf;         // REF
    reg        sk;         // the k come from the scanner: SPARSE or REF
    reg        ab;         // ACC_BIAS
    reg        ny;         // NO_Y: Y only to the X bank / the Y_SUM row
    reg        ys;         // Y_SUM
    reg [ 1:0] ys_ps;      // ... shift of the sums
    reg [ 5:0] ys_ls, ys_rs;
    reg        po;         // P_OUTER: pass-outer order, pass buffer, packer

    wire [12:0] n_in = cfg_n[12:0];
    wire [ 6:0] m_in = cfg_m[6:0];
    // packed mode needs int8 weights (|lo*x| < 2^15) in [N][K] order
    wire        pk_in = !cfg_flags[1] && (cfg_w_off[8:0] == 9'd0);
    wire        po_in = cfg_flags[5] && !pk_in && !cfg_flags[0] && !cfg_flags[2] &&
                        (n_in <= 13'd128);   // pass buffer entry: g < 16
    wire        xrb_in = cfg_flags[3] && cfg_flags[2];
    wire        sp_in  = cfg_flags[6] && cfg_flags[2] && pk_in;
    wire        rf_in  = cfg_flags[13] && xrb_in && pk_in;
    wire        yxb_in = cfg_flags[4] && xrb_in && pk_in;
    wire        yxbb_in = cfg_flags[7] && !xrb_in && pk_in;
    wire [11:0] xb0_in = xrb_in ? 12'd3072 : 12'd0;   // X read base

    // ------------------------------------------------------------------
    // request generator
    // ------------------------------------------------------------------
    localparam RQ_IDLE = 3'd0, RQ_BIAS = 3'd1, RQ_X = 3'd2, RQ_W = 3'd3, RQ_WT = 3'd4, RQ_DONE = 3'd5,
               RQ_SW = 3'd6;
    reg [ 2:0] rqs;
    reg [11:0] rq_cnt;     // rows (X), k (WT)
    reg [ 9:0] rq_g;       // group (W)
    reg [ 4:0] rq_c;       // channel in group (W)
    reg [31:0] rq_ptr;
    reg [ 9:0] g_cdone;    // groups whose tiles have all been issued
    reg        rq_xkeep;   // X_KEEP: no X requests
    // P_OUTER with normal W (Q.K^T): X pass 0 first, then W, then the rest
    // of X, so pass 0's tiles start as W's groups arrive (each group is a few
    // rows of W) instead of after all of W
    reg        rq_xph;     // 0: X pass 0 (then W), 1: the rest of X
    reg [31:0] rq_xsave;   // X pointer to resume at after W

    // SPARSE: one request per run of used columns, the same runs per group
    reg  [10:0] sr_i;      // run
    reg         sr_rdy;    // sr_q is run sr_i
    wire [17:0] sr_q;      // {start, len - 1}
    wire [10:0] sr_n;      // runs
    wire        sr_last = (sr_i == sr_n - 11'd1);

    wire       rq_fire = rq_valid && rq_ready;
    wire [4:0] rq_ncols = (rq_g == NG - 10'd1) ? last_nc : GW;
    // W group g may be requested once group g-2 has been fully consumed
    // (P_OUTER: W stays whole in the banks, so all of it at once)
    wire       rq_w_ok = po || (rq_g < g_cdone + 10'd2);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rqs <= RQ_IDLE; rq_valid <= 1'b0; rq_addr <= 0; rq_len <= 0; rq_tag <= 0;
            rq_cnt <= 0; rq_g <= 0; rq_c <= 0; rq_ptr <= 0; rq_xkeep <= 1'b0;
            rq_xph <= 1'b0; rq_xsave <= 0; sr_i <= 0; sr_rdy <= 1'b0;
        end else begin
            if (rq_fire) rq_valid <= 1'b0;
            sr_rdy <= 1'b1;
            case (rqs)
                RQ_IDLE: if (start) begin
                    rq_cnt <= 0; rq_g <= 0; rq_c <= 0; sr_i <= 0;
                    rq_ptr <= cfg_x_addr;
                    rq_xkeep <= cfg_flags[2];
                    rq_xph <= 1'b1;
                    if (po_in && !cfg_flags[1]) begin
                        // P_OUTER, normal W: X pass 0, W, rest of X
                        rq_xph <= 1'b0;
                        rqs <= RQ_X;
                    end else if (po_in) begin
                        // P_OUTER, transposed W: W first (no bias), X after it
                        rq_ptr <= cfg_w_addr;
                        rqs <= RQ_WT;
                    end else if (cfg_flags[0] && !cfg_flags[12]) begin
                        rqs <= RQ_BIAS;
                        rq_valid <= 1'b1;
                        rq_addr  <= cfg_b_addr;
                        rq_len   <= {n_in[12:0], 2'b00};
                        rq_tag   <= TAG_B;
                    end else begin
                        rqs <= RQ_X;
                    end
                end
                RQ_BIAS: if (rq_fire) rqs <= RQ_X;
                RQ_X: if (!rq_valid || rq_fire) begin
                    if (!rq_xph && (rq_cnt == 12'd25 || rq_cnt == {5'd0, M})) begin
                        // P_OUTER, normal W: pass 0 requested, now W
                        rq_xph   <= 1'b1;
                        rq_xsave <= rq_ptr;
                        rq_ptr   <= cfg_w_addr;
                        rqs      <= RQ_W;
                    end else if (rq_cnt == {5'd0, M} || rq_xkeep) begin
                        rq_cnt <= 0;
                        rq_ptr <= cfg_w_addr;
                        rqs <= po ? RQ_DONE : wtrans ? RQ_WT : sp ? RQ_SW : RQ_W;
                    end else begin
                        rq_valid <= 1'b1;
                        rq_addr  <= rq_ptr;
                        rq_len   <= {8'd0, K};
                        rq_tag   <= TAG_X;
                        rq_ptr   <= rq_ptr + cfg_x_stride;
                        rq_cnt   <= rq_cnt + 12'd1;
                    end
                end
                RQ_WT: if (!rq_valid || rq_fire) begin
                    if (rq_cnt == K) begin
                        rq_cnt <= 0;
                        rq_ptr <= cfg_x_addr;
                        rqs <= po ? RQ_X : RQ_DONE;
                    end else begin
                        rq_valid <= 1'b1;
                        rq_addr  <= rq_ptr;
                        rq_len   <= {7'd0, N};
                        rq_tag   <= TAG_WT;
                        rq_ptr   <= rq_ptr + cfg_w_stride;
                        rq_cnt   <= rq_cnt + 12'd1;
                    end
                end
                RQ_W: if (!rq_valid || rq_fire) begin
                    if (rq_g == NG) begin
                        // P_OUTER: back to X after pass 0 (rq_cnt rows done)
                        rq_ptr <= rq_xsave;
                        rqs <= po ? RQ_X : RQ_DONE;
                    end else if (rq_w_ok) begin
                        rq_valid <= 1'b1;
                        rq_addr  <= rq_ptr;
                        rq_len   <= {8'd0, K};
                        rq_tag   <= TAG_W;
                        rq_ptr   <= rq_ptr + cfg_w_stride;
                        if (rq_c == rq_ncols - 5'd1) begin
                            rq_c <= 0;
                            rq_g <= rq_g + 10'd1;
                        end else begin
                            rq_c <= rq_c + 5'd1;
                        end
                    end
                end
                RQ_SW: if (!rq_valid || rq_fire) begin
                    if (rq_g == NG || sr_n == 11'd0) begin
                        rqs <= RQ_DONE;
                    end else if (rq_w_ok && sr_rdy) begin
                        rq_valid <= 1'b1;
                        rq_addr  <= rq_ptr + {17'd0, sr_q[17:7], 4'd0};
                        rq_len   <= {8'd0, {1'b0, sr_q[6:0]} + 8'd1, 4'd0};
                        rq_tag   <= TAG_WT;
                        sr_rdy   <= 1'b0;
                        if (sr_last) begin
                            sr_i   <= 0;
                            rq_g   <= rq_g + 10'd1;
                            rq_ptr <= rq_ptr + cfg_w_stride;
                        end else begin
                            sr_i <= sr_i + 11'd1;
                        end
                    end
                end
                RQ_DONE: if (!rq_valid && !busy) rqs <= RQ_IDLE;
                default: rqs <= RQ_IDLE;
            endcase
        end
    end

    // SPARSE: the runs requested, for the loader: {last of group, start, len - 1}
    (* ram_style = "distributed" *) reg [18:0] zf [0:31];
    reg  [5:0]  zf_wp, zf_rp;
    wire        zf_push = (rqs == RQ_SW) && (!rq_valid || rq_fire) && (rq_g != NG) &&
                          (sr_n != 11'd0) && rq_w_ok && sr_rdy;
    wire [18:0] zf_q = zf[zf_rp[4:0]];
    always @(posedge clk) if (zf_push) zf[zf_wp[4:0]] <= {sr_last, sr_q};

    // ------------------------------------------------------------------
    // loader: reader words -> buffers
    // ------------------------------------------------------------------
    // bias
    reg [11:0] lb_n2;      // n/2
    reg        lb_odd;
    // X
    reg [ 9:0] lx_i;       // word in row
    reg [ 4:0] lx_r;       // bank
    reg [11:0] lx_base;    // slot base
    reg [ 6:0] lx_rows;    // rows completed
    // W normal
    reg [ 9:0] lw_i;
    reg [ 4:0] lw_c;
    reg [ 9:0] lw_g;       // groups completed
    reg [ 9:0] lw_gb;      // P_OUTER: word base of group lw_g (lw_g * KW)
    // W transposed
    reg [10:0] lt_i;       // word in row
    reg [11:0] lt_k;       // row (k)
    reg [ 9:0] lt_gb;      // group base (g*KW)
    reg        lt_done;
    // W, SPARSE: 4 words per column, column lz_k of a run of lz_n + 1 more
    reg        lz_v, lz_l;
    reg [ 1:0] lz_i;
    reg [10:0] lz_k;
    reg [ 6:0] lz_n;
    reg        lz_end;     // last word of the run taken (combinational)

    wire [4:0] lw_ncols = (lw_g == NG - 10'd1) ? last_nc : GW;
    wire [3:0] lw_bank  = pk ? lw_c[3:0] : {lw_c[2:0], 1'b0};
    wire       x_ready  = (lx_rows == M);

    // buffer write ports
    reg  [ 3:0] xb_we   [0:R-1];
    // write port shared by the 25 X banks: replicate to shorten the routes
    (* max_fanout = 8 *) reg  [11:0] xb_wa;
    (* max_fanout = 8 *) reg  [31:0] xb_wd;
    reg  [ 3:0] wb_we   [0:NB-1];
    reg  [ 9:0] wb_wa;
    reg  [31:0] wb_wd   [0:NB-1];
    reg         bb_we0, bb_we1;
    reg  [10:0] bb_wa;
    reg  [31:0] bb_wd, bb_wd1;

    // P_OUTER: pass buffer write (set in the segment section): one 8-byte
    // segment into entry pw_bi of the two bias banks (bank 0 bytes 0..3)
    reg         pw_v;
    reg  [ 9:0] pw_bi;
    reg  [63:0] pw_d;

    // ACC_BIAS: the sums of one feed step back into both bias banks
    reg         bw_v1, bw_v2;
    reg  [10:0] bw_a1, bw_a2;
    wire [31:0] bw_d0, bw_d1;

    // Y_XBANK: drain words into the X banks (set in the drain section)
    reg        dx_v, dx_p;
    reg [ 4:0] dx_bank;
    reg [11:0] dx_wa;
    reg [31:0] dx_wd, dx_wd1;
    reg [12:0] dx_nz;        // sparse mask position of the word (mq_push_nz)
    reg        dx_w1;        // second word of the segment

    // read bus registered once at the GEMM's input (timing, 105 MHz: the
    // reader's output fans out to the 25 X banks and 16 W banks across the
    // array). The loader works one cycle later; everything that waits for
    // loaded data watches the loader's counters, and done waits for tiles
    // that need every loaded word, so nothing else changes.
    reg        rdq_v;
    reg [ 2:0] rdq_tag;
    reg [31:0] rdq_d;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rdq_v <= 1'b0;
        else        rdq_v <= rd_valid;
    end
    always @(posedge clk) begin
        rdq_tag <= rd_tag;
        rdq_d   <= rd_data;
    end

    always @(*) lz_end = sp && rdq_v && (rdq_tag == TAG_WT) && (lz_i == 2'd3) && (lz_n == 7'd0);
    wire zf_pop = (zf_wp != zf_rp) && (!lz_v || lz_end);

    integer li;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            zf_wp <= 0; zf_rp <= 0;
            lz_v <= 1'b0; lz_l <= 1'b0; lz_i <= 0; lz_k <= 0; lz_n <= 0;
        end else if (start) begin
            zf_wp <= 0; zf_rp <= 0; lz_v <= 1'b0; lz_i <= 0;
        end else begin
            if (zf_push) zf_wp <= zf_wp + 6'd1;
            if (sp && rdq_v && rdq_tag == TAG_WT) begin
                lz_i <= lz_i + 2'd1;
                if (lz_i == 2'd3) begin
                    lz_k <= lz_k + 11'd1;
                    lz_n <= lz_n - 7'd1;
                end
                if (lz_end) lz_v <= 1'b0;
            end
            if (zf_pop) begin
                zf_rp <= zf_rp + 6'd1;
                lz_v  <= 1'b1;
                {lz_l, lz_k, lz_n} <= zf_q;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lb_n2 <= 0; lb_odd <= 0;
            lx_i <= 0; lx_r <= 0; lx_base <= 0; lx_rows <= 0;
            lw_i <= 0; lw_c <= 0; lw_g <= 0; lw_gb <= 0;
            lt_i <= 0; lt_k <= 0; lt_gb <= 0; lt_done <= 1'b0;
            for (li = 0; li < R; li = li + 1) xb_we[li] <= 4'd0;
            for (li = 0; li < NB; li = li + 1) begin wb_we[li] <= 4'd0; wb_wd[li] <= 0; end
            xb_wa <= 0; xb_wd <= 0; wb_wa <= 0;
            bb_we0 <= 1'b0; bb_we1 <= 1'b0; bb_wa <= 0; bb_wd <= 0; bb_wd1 <= 0;
        end else begin
            for (li = 0; li < R; li = li + 1) xb_we[li] <= 4'd0;
            for (li = 0; li < NB; li = li + 1) wb_we[li] <= 4'd0;
            bb_we0 <= 1'b0; bb_we1 <= 1'b0;
            if (start) begin
                lb_n2 <= 0; lb_odd <= 0;
                lx_i <= 0; lx_r <= 0; lx_base <= 0;
                lx_rows <= cfg_flags[2] ? m_in : 7'd0;  // X_KEEP: X already loaded
                lw_i <= 0; lw_c <= 0; lw_g <= 0; lw_gb <= 0;
                lt_i <= 0; lt_k <= 0; lt_gb <= 0; lt_done <= 1'b0;
            end else if (rdq_v) begin
                case (rdq_tag)
                    TAG_B: begin
                        bb_wa <= lb_n2[10:0];
                        bb_wd <= rdq_d;
                        bb_wd1 <= rdq_d;
                        bb_we0 <= !lb_odd;
                        bb_we1 <= lb_odd;
                        lb_odd <= !lb_odd;
                        if (lb_odd) lb_n2 <= lb_n2 + 12'd1;
                    end
                    TAG_X: begin
                        xb_we[lx_r] <= 4'hF;
                        xb_wa <= lx_base + {2'd0, lx_i};
                        xb_wd <= rdq_d;
                        if (lx_i == KW - 10'd1) begin
                            lx_i <= 0;
                            lx_rows <= lx_rows + 7'd1;
                            if (lx_r == R - 1) begin
                                lx_r <= 0;
                                lx_base <= lx_base + {2'd0, KW};
                            end else begin
                                lx_r <= lx_r + 5'd1;
                            end
                        end else begin
                            lx_i <= lx_i + 10'd1;
                        end
                    end
                    TAG_W: begin
                        wb_we[lw_bank] <= 4'hF;
                        wb_wa <= (po ? lw_gb : {lw_g[0], 9'd0}) + lw_i;
                        wb_wd[lw_bank] <= rdq_d;
                        if (lw_i == KW - 10'd1) begin
                            lw_i <= 0;
                            if (lw_c == lw_ncols - 5'd1) begin
                                lw_c <= 0;
                                lw_g <= lw_g + 10'd1;
                                lw_gb <= lw_gb + KW;
                            end else begin
                                lw_c <= lw_c + 5'd1;
                            end
                        end else begin
                            lw_i <= lw_i + 10'd1;
                        end
                    end
                    TAG_WT: if (sp) begin
                        // word lz_i of column lz_k: channels 4 lz_i .. + 3
                        for (li = 0; li < 4; li = li + 1) begin
                            wb_we[{lz_i, li[1:0]}] <= 4'b0001 << lz_k[1:0];
                            wb_wd[{lz_i, li[1:0]}] <= {4{rdq_d[8*li +: 8]}};
                        end
                        wb_wa <= {lw_g[0], lz_k[10:2]};
                        if (lz_end && lz_l) lw_g <= lw_g + 10'd1;
                    end else begin
                        // word lt_i holds columns 4*lt_i .. 4*lt_i+3 of row lt_k
                        // (plain mode: column c of the group in bank 2c)
                        for (li = 0; li < 4; li = li + 1) begin
                            wb_we[{lt_i[0], li[1:0], 1'b0}] <= 4'b0001 << lt_k[1:0];
                            wb_wd[{lt_i[0], li[1:0], 1'b0}] <= {4{rdq_d[8*li +: 8]}};
                        end
                        wb_wa <= lt_gb + {8'd0, lt_k[11:2]};
                        if (lt_i == NWT - 11'd1) begin
                            lt_i  <= 0;
                            lt_gb <= 0;
                            lt_k  <= lt_k + 12'd1;
                            if (lt_k == K - 12'd1) lt_done <= 1'b1;
                        end else begin
                            lt_i <= lt_i + 11'd1;
                            if (lt_i[0]) lt_gb <= lt_gb + KW;
                        end
                    end
                    default: ;
                endcase
            end
            // LayerNorm engine writes while the GEMM is idle:
            // never at the same time as an X load
            if (ext_xb_v) begin
                xb_we[ext_xb_bank] <= 4'hF;
                xb_wa <= ext_xb_wa;
                xb_wd <= ext_xb_wd;
            end
            // Y_XBANK: drain words (only with X_KEEP, so never with an X load;
            // the LayerNorm engine only writes while the GEMM is idle)
            if (dx_v) begin
                xb_we[dx_bank] <= 4'hF;
                xb_wa <= dx_wa;
                xb_wd <= dx_wd;
            end
            // ACC_BIAS (the bias was loaded before the first tile)
            if (bw_v2) begin
                bb_we0 <= 1'b1;
                bb_we1 <= 1'b1;
                bb_wa  <= bw_a2;
                bb_wd  <= bw_d0;
                bb_wd1 <= bw_d1;
            end
            // P_OUTER pass buffer (no bias, so never with a TAG_B word)
            if (pw_v) begin
                bb_we0 <= 1'b1;
                bb_we1 <= 1'b1;
                bb_wa  <= {1'b0, pw_bi};
                bb_wd  <= pw_d[31:0];
                bb_wd1 <= pw_d[63:32];
            end
        end
    end

    // ------------------------------------------------------------------
    // tile sequencer
    // ------------------------------------------------------------------
    reg        sq_run;     // issuing a tile
    reg        sq_fin;     // all tiles issued
    reg [ 9:0] sq_g;
    reg [ 2:0] sq_p;
    reg [11:0] sq_k;
    reg [11:0] sq_xbase;   // p*KW
    reg [ 9:0] sq_wbase;   // W region of group g
    reg [ 6:0] credits;    // free drain FIFO rows not yet reserved
    reg        pop_row;    // drain FIFO pop (from the requant stage)
    reg [ 6:0] sq_xt;      // P_OUTER: X rows pass sq_p needs, 25 * (sq_p + 1)

    // P_OUTER: W group sq_g (all of W when transposed), and X up to pass sq_p
    // (lx_rows never exceeds M)
    // (P_OUTER with normal W: group sq_g is in, as in normal mode; W stays
    // whole in the banks at g*KW)
    // (SPARSE without any used column: no W at all, only the bias must be in)
    reg  sp_none;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) sp_none <= 1'b0;
        else        sp_none <= sp && busy && (rqs == RQ_DONE) && (sr_n == 11'd0) &&
                               !rq_valid && rd_idle && !rd_valid && !rdq_v;
    wire w_ready_g = wtrans ? lt_done : (lw_g > sq_g) || sp_none;
    wire x_ready_p = po ? (x_ready || lx_rows >= sq_xt) : x_ready;
    wire tile_ok   = busy && !sq_run && !sq_fin && x_ready_p && w_ready_g && (credits >= R);

    // SPARSE: the k to issue come from the scanner, with gaps in time. Rows
    // finish one per cycle, so two tiles must end at least 25 cycles apart.
    wire        sk_v, sk_first, sk_last;
    wire [10:0] sk_k;
    reg  [ 4:0] sq_hold;
    wire        sq_act = tile_ok || sq_run;
    wire        sk_ok  = sk_v && !(sk_last && sq_hold != 5'd0);
    wire        sk_take = sk && sq_act && sk_ok;
    wire [11:0] sq_ki  = sk ? {1'b0, sk_k} : sq_k;
    wire        sq_kf  = sk ? sk_first : (sq_k == 12'd0);
    wire        sq_kl  = sk ? sk_last  : (sq_k == K - 12'd1);

    // control word presented to row 0 (registered)
    reg        c_valid, c_first, c_last;
    reg [11:0] c_xaddr;
    reg [ 1:0] c_sel;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sq_run <= 1'b0; sq_fin <= 1'b0; sq_g <= 0; sq_p <= 0; sq_k <= 0;
            sq_xbase <= 0; sq_wbase <= 0; credits <= FD; g_cdone <= 0; sq_xt <= 0;
            c_valid <= 1'b0; c_first <= 1'b0; c_last <= 1'b0;
            c_xaddr <= 0; c_sel <= 0; sq_hold <= 0;
        end else begin
            if (sk_take && sk_last)   sq_hold <= 5'd24;
            else if (sq_hold != 5'd0) sq_hold <= sq_hold - 5'd1;
            credits <= credits - (tile_ok ? 7'd25 : 7'd0) + (pop_row ? 7'd1 : 7'd0);
            c_valid <= 1'b0; c_first <= 1'b0; c_last <= 1'b0;
            if (ext_rd_v) c_xaddr <= ext_rd_ra;    // GEMM idle: no tile
            if (start) begin
                sq_run <= 1'b0; sq_fin <= 1'b0; sq_g <= 0; sq_p <= 0; sq_k <= 0;
                sq_xbase <= xb0_in; sq_wbase <= 0; g_cdone <= 0; sq_xt <= 7'd25;
            end else if (sq_act && sk && !sk_ok) begin
                sq_run <= 1'b1;        // tile open, no k this cycle
            end else if (sq_act) begin
                c_valid <= 1'b1;
                c_first <= sq_kf;
                c_last  <= sq_kl;
                c_xaddr <= sq_xbase + {2'd0, sq_ki[11:2]};
                c_sel   <= sq_ki[1:0];
                if (sq_kl) begin
                    sq_run <= 1'b0;
                    sq_k   <= 0;
                    if (po) begin
                        // P_OUTER: groups inside a pass, W group g at g*KW
                        if (sq_g == NG - 10'd1) begin
                            sq_g <= 0;
                            sq_wbase <= 0;
                            if (sq_p == NP - 3'd1) begin
                                sq_fin <= 1'b1;
                            end else begin
                                sq_p <= sq_p + 3'd1;
                                sq_xbase <= sq_xbase + {2'd0, KW};
                                sq_xt <= sq_xt + 7'd25;
                            end
                        end else begin
                            sq_g <= sq_g + 10'd1;
                            sq_wbase <= sq_wbase + KW;
                        end
                    end else if (sq_p == NP - 3'd1) begin
                        sq_p <= 0;
                        sq_xbase <= xrb ? 12'd3072 : 12'd0;
                        sq_g <= sq_g + 10'd1;
                        g_cdone <= g_cdone + 10'd1;
                        sq_wbase <= wtrans ? sq_wbase + KW : {~sq_g[0], 9'd0};
                        if (sq_g == NG - 10'd1) sq_fin <= 1'b1;
                    end else begin
                        sq_p <= sq_p + 3'd1;
                        sq_xbase <= sq_xbase + {2'd0, KW};
                    end
                end else begin
                    sq_run <= 1'b1;
                    sq_k   <= sq_k + 12'd1;
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // buffers
    // ------------------------------------------------------------------
    // W read address, one copy per W bank (wa_cp[gc]).
    // Timing (fanout): the banks sit all over the chip, and one register
    // driving all 16 read addresses was the worst path (route only). keep
    // stops synthesis from merging the equal registers again.
    // The copies load sq_wbase + sq_ki[11:2] every cycle, with no enable: in
    // a cycle with c_valid = 1 it is the address of the word being issued
    // (the same value and cycle as before the copies). In other cycles it
    // differs, but then the W word read is never used: the rows use wreg
    // only when v4 / f4 (c_valid delayed) is set.
    (* keep = "true" *) reg [9:0] wa_cp [0:NB-1];
    integer iw;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) for (iw = 0; iw < NB; iw = iw + 1) wa_cp[iw] <= 10'd0;
        else        for (iw = 0; iw < NB; iw = iw + 1) wa_cp[iw] <= sq_wbase + sq_ki[11:2];

    wire [31:0] wb_rd [0:NB-1];
    genvar gc, gr;
    generate
        for (gc = 0; gc < NB; gc = gc + 1) begin : g_wb
            npu_sdp_ram #(.DEPTH(1024), .AW(10)) u_wb (
                .clk(clk), .we(wb_we[gc]), .waddr(wb_wa), .wdata(wb_wd[gc]),
                .raddr(wa_cp[gc]), .rdata(wb_rd[gc]));
        end
    endgenerate

    wire [31:0] bb_rd0, bb_rd1;
    reg  [10:0] bb_ra;
    // N <= 2048: n/2 <= 1023, so address bit 10 is always 0.
    // P_OUTER uses both banks as the pass buffer (bank 1 = bytes 4..7).
    npu_sdp_ram #(.DEPTH(1024), .AW(10)) u_bb0 (
        .clk(clk), .we({4{bb_we0}}), .waddr(bb_wa[9:0]), .wdata(bb_wd), .raddr(bb_ra[9:0]), .rdata(bb_rd0));
    npu_sdp_ram #(.DEPTH(1024), .AW(10)) u_bb1 (
        .clk(clk), .we({4{bb_we1}}), .waddr(bb_wa[9:0]), .wdata(bb_wd1), .raddr(bb_ra[9:0]), .rdata(bb_rd1));

    // ------------------------------------------------------------------
    // W path: bank read (S+1) -> byte select + offset (S+2) -> down the rows
    // X path (row r): control arrives at S+r, RAM data S+r+1, xv S+r+2 (t0)
    // MAC: pre-add t1, m t2, p updated at the end of t2; the wrap counter
    // and row_done at t3, when p and c_next are final.
    // ------------------------------------------------------------------
    function signed [8:0] sbyte;     // sign-extended byte 'sel' of word w
        input [31:0] w;
        input [ 1:0] sel;
        reg   [ 7:0] b;
        begin
            b = w >> {sel, 3'b000};
            sbyte = {b[7], b};
        end
    endfunction

    reg [1:0] w_sel1;
    always @(posedge clk) w_sel1 <= c_sel;

    // wvec[r] = per DSP {hi[7:0], lo[8:0]} seen by row r
    wire [17*C-1:0] wvec [0:R-1];
    // ctl[r] = {valid, first, last, sel[1:0], xaddr[11:0]} seen by row r
    wire [16:0]    ctl  [0:R-1];
    // finished-row results, per DSP {c[11:0], p[43:0]}
    wire [CW*C-1:0] rowvec [0:R-1];
    wire [R-1:0]    row_done;

    assign ctl[0] = {c_valid, c_first, c_last, c_sel, c_xaddr};

    // X bank reads for the LayerNorm engine: the address goes down the rows
    // with the control chain (as c_xaddr), the bank number next to it. Row r
    // puts its bank's word on a second chain if the number is its own, and
    // the words leave at the last row.
    wire [ 4:0] xr_b [0:R-1];     // bank asked for, seen by row r (31: none)
    wire [31:0] xr_q [0:R-1];     // words of rows 0..r
    reg  [ 4:0] xr_b0;
    reg  [26:0] xr_v;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin xr_b0 <= 5'd31; xr_v <= 27'd0; end
        else begin
            xr_b0 <= ext_rd_v ? ext_rd_bank : 5'd31;
            xr_v  <= {xr_v[25:0], ext_rd_v};
        end
    assign xr_b[0]  = xr_b0;
    assign ext_rq_v = xr_v[26];
    assign ext_rq   = xr_q[R-1];

    // X offset: goes down the rows with the control word it belongs to (of a
    // k), then each row's own copy (xo_r). Constant (xo), or -ref[k] with REF.
    (* ram_style = "distributed" *) reg [31:0] refm [0:127];
    always @(posedge clk) if (ref_we) refm[ref_a] <= ref_d;
    wire [31:0] rf_w  = refm[sq_ki[8:2]];
    wire [ 7:0] rf_b  = rf_w >> {sq_ki[1:0], 3'b000};
    wire [ 8:0] xofs [0:R-1];
    reg  [ 8:0] c_xo;
    always @(posedge clk) c_xo <= rf ? 9'd0 - {rf_b[7], rf_b} : xo;
    assign xofs[0] = c_xo;

    generate
        for (gr = 0; gr < R; gr = gr + 1) begin : g_row
            // ---- W pipeline register for this row ----
            reg [17*C-1:0] wreg;
            if (gr == 0) begin : g_w0
                integer jc;
                reg [8:0] hv;
                always @(posedge clk)
                    for (jc = 0; jc < C; jc = jc + 1) begin
                        hv = sbyte(wb_rd[2*jc+1], w_sel1);
                        wreg[17*jc +: 9]     <= sbyte(wb_rd[2*jc], w_sel1) + $signed(wo);
                        wreg[17*jc + 9 +: 8] <= pk ? hv[7:0] : 8'd0;
                    end
            end else begin : g_wn
                always @(posedge clk) wreg <= wvec[gr-1];
            end
            assign wvec[gr] = wreg;

            // ---- control chain ----
            if (gr > 0) begin : g_c
                reg [16:0] creg;
                always @(posedge clk) creg <= ctl[gr-1];
                assign ctl[gr] = creg;
            end
            wire        cv  = ctl[gr][16];
            wire        cf  = ctl[gr][15];
            wire        cl  = ctl[gr][14];
            wire [ 1:0] cs  = ctl[gr][13:12];
            wire [11:0] cxa = ctl[gr][11:0];
            if (gr > 0) begin : g_xo
                reg [8:0] xq;
                always @(posedge clk) xq <= xofs[gr-1];
                assign xofs[gr] = xq;
            end

            // ---- X bank ----
            wire [31:0] xrd;
            npu_xbank u_xb (
                .clk(clk), .we(xb_we[gr][0]), .waddr(xb_wa), .wdata(xb_wd),
                .raddr(cxa), .rdata(xrd));

            // ---- X bank reads for the LayerNorm engine ----
            reg [31:0] xrq;
            reg        xrs;
            always @(posedge clk) xrs <= (xr_b[gr] == gr);
            if (gr == 0) begin : g_r0
                always @(posedge clk) xrq <= xrs ? xrd : 32'd0;
            end else begin : g_rn
                reg [4:0] xrb_q;
                always @(posedge clk) xrb_q <= xr_b[gr-1];
                assign xr_b[gr] = xrb_q;
                always @(posedge clk) xrq <= (xrs ? xrd : 32'd0) | xr_q[gr-1];
            end
            assign xr_q[gr] = xrq;

            reg [1:0] sel1;
            reg       v1, f1, l1, v2, f2, l2, v3, f3, l3, v4, f4, l4;
            reg       upd3, ld3;   // t3: p was updated at the end of t2 / was loaded
            // d5 gates the 448-bit row capture: let synthesis replicate it
            (* max_fanout = 32 *) reg d5;
            // Timing (fanout): this row's own copy of the X offset (xofs above);
            // the X value is copied per DSP (xv in g_mac below), because its
            // sign bit drives 10 B inputs of each DSP. keep stops synthesis
            // from merging the equal registers again.
            (* keep = "true" *) reg [8:0] xo_r;
            wire signed [8:0] xsum = sbyte(xrd, sel1) + $signed(xo_r);
            always @(posedge clk) begin
                sel1 <= cs;
                v1 <= cv; f1 <= cf & cv; l1 <= cl & cv;
                xo_r <= xofs[gr];
                v2 <= v1; f2 <= f1; l2 <= l1;
                v3 <= v2; f3 <= f2; l3 <= l2;
                v4 <= v3; f4 <= f3; l4 <= l3;
                upd3 <= v4; ld3 <= f4;
            end
            always @(posedge clk or negedge rst_n)
                if (!rst_n) d5 <= 1'b0; else d5 <= l4;
            assign row_done[gr] = d5;

            // ---- 8 DSPs ----
            for (gc = 0; gc < C; gc = gc + 1) begin : g_mac
                wire signed [43:0] p;
                (* keep = "true" *) reg signed [8:0] xv;
                always @(posedge clk) xv <= xsum;
                npu_mac2 u_mac (.clk(clk), .x(xv), .hi(wreg[17*gc + 9 +: 8]),
                                .lo(wreg[17*gc +: 9]), .ce(v4), .load(f4), .p(p));
                // wrap counter of the low 16-bit field (packed mode). s = sign
                // of the lo product (a zero product never moves bit 15);
                // u15 = p[15] before the update (0 before a load).
                reg        s1, s2, s3, u15;
                reg [11:0] c;
                always @(posedge clk) begin
                    s1 <= wreg[17*gc + 8] ^ xv[8];
                    s2 <= s1;
                    if (v4) begin
                        s3  <= s2;
                        u15 <= f4 ? 1'b0 : p[15];
                    end
                end
                wire        inc = upd3 &&  u15 && !p[15] && !s3;   // carried out
                wire        dec = upd3 && !u15 &&  p[15] &&  s3;   // borrowed
                wire [11:0] c_next = (ld3 ? 12'd0 : c) +
                                     (inc ? 12'd1 : (dec ? 12'hFFF : 12'd0));
                always @(posedge clk) c <= c_next;
                assign rowvec[gr][CW*gc +: CW] = {c_next, p};
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // capture finished rows (row_done is one-hot) -> drain FIFO
    // two-level AND-OR: 5 groups of 5 rows, then 5 -> 1
    // ------------------------------------------------------------------
    reg [CW*C-1:0] cap1 [0:4];
    reg [4:0]      cap1_v;
    reg [CW*C-1:0] cap2;
    reg            cap2_v;
    generate
        for (gr = 0; gr < 5; gr = gr + 1) begin : g_cap
            wire [CW*C-1:0] part =
                ({CW*C{row_done[5*gr+0]}} & rowvec[5*gr+0]) |
                ({CW*C{row_done[5*gr+1]}} & rowvec[5*gr+1]) |
                ({CW*C{row_done[5*gr+2]}} & rowvec[5*gr+2]) |
                ({CW*C{row_done[5*gr+3]}} & rowvec[5*gr+3]) |
                ({CW*C{row_done[5*gr+4]}} & rowvec[5*gr+4]);
            always @(posedge clk) cap1[gr] <= part;
            always @(posedge clk or negedge rst_n)
                if (!rst_n) cap1_v[gr] <= 1'b0;
                else        cap1_v[gr] <= |row_done[5*gr +: 5];
        end
    endgenerate
    always @(posedge clk) cap2 <= cap1[0] | cap1[1] | cap1[2] | cap1[3] | cap1[4];
    always @(posedge clk or negedge rst_n)
        if (!rst_n) cap2_v <= 1'b0; else cap2_v <= |cap1_v;

    (* ram_style = "distributed" *) reg [CW*C-1:0] dfifo [0:FD-1];
    reg [6:0] df_wp, df_rp;
    always @(posedge clk) if (cap2_v) dfifo[df_wp[5:0]] <= cap2;
    wire       df_empty = (df_wp == df_rp);
    wire [CW*C-1:0] df_head = dfifo[df_rp[5:0]];

    // ------------------------------------------------------------------
    // drain: pop rows, requantize, emit segments
    // ------------------------------------------------------------------
    reg [ 9:0] dg;
    reg [ 2:0] dp;
    reg [ 4:0] dr;
    reg [ 6:0] dt;          // token = 25*dp + dr
    reg [31:0] d_gaddr;     // y + 8*dg
    reg [31:0] d_rowaddr;   // y + dt*ys + 8*dg
    reg [11:0] d_xslot;     // Y_XBANK: dp * ceil(N/4)
    reg [CW*C-1:0] hold;
    reg [31:0] hold_addr;
    reg [ 4:0] hold_nb;     // channels in this row (1..GW)
    reg [ 9:0] hold_g;
    reg [ 4:0] hold_xb;     // Y_XBANK: bank (dr) and word (slot + 4g) of the row
    reg [11:0] hold_xwa;
    reg [ 2:0] hold_end;    // last feed step: 3 (one segment) or 7 (two)
    reg        rq_busy;
    reg [ 2:0] rq_j;        // feed step: 2 channels per step, 4 steps per segment
    reg [ 3:0] inflight;    // segments of kept rows popped, not yet pushed
    reg [ 6:0] d_tb;        // P_OUTER: first token of pass dp (25 * dp)
    reg [ 2:0] hold_p;      // for the sparse mask: pass, first / last row
    reg        hold_r0, hold_rl;
    reg [ 9:0] hold_bi;     // P_OUTER: pass buffer entry {dp[0], dr, dg[3:0]}
    reg        hold_lg;     // P_OUTER: the row's last group (row complete)
    reg [ 6:0] e_t;         // P_OUTER emitter: next row to read back
    reg        hold_ys;     // Y_SUM: the row being fed is the group's sum row
    reg        ys_wait;     // ... the group's last row was popped, sum row to come
    reg [ 4:0] ys_cnt;      // ... cycles until the sums are complete

    // d_lastg == (dg == NG - 1), kept in a register (timing: the compare
    // was in front of do_pop). dg only changes at start (to 0, NG becomes
    // ng_in) and when a group ends (to dg + 1: dg + 1 == NG - 1 is
    // dg == NG - 2, 10-bit arithmetic as before).
    reg        d_lastg;
    wire [9:0] ng_in = pk_in ? (n_in + 13'd15) >> 4 : (n_in + 13'd7) >> 3;
    wire [4:0] d_nb   = d_lastg ? last_nc : GW;
    wire       d_two  = pk && (d_nb > 5'd8);       // row needs two segments
    wire [4:0] d_nseg = d_two ? 5'd2 : 5'd1;
    wire d_keep   = (dt < M);
    wire can_take = !rq_busy || (rq_j == hold_end);
    // P_OUTER: rows go to the pass buffer, not to the writer; pass dp may
    // reuse its half once the emitter has read pass dp - 2 (e_t >= d_tb - 25)
    // Registered (timing, 100 MHz: the add and compare were in front of
    // do_pop). From last cycle's e_t, which only grows by 1 a cycle, so the
    // value is at worst one cycle late in becoming true; for the cycle after
    // d_tb grows (a new pass) it is forced false.
    reg  pb_free_r, tb_chg;
    wire pb_free  = pb_free_r && !tb_chg;
    // Y_SUM: the sum row needs the values of the row popped last: 8 feed steps,
    // the feed register, 9 requant stages and 2 accumulator stages. No row is
    // popped until it is on its way (the next group's rows load the
    // accumulators again when they leave the requant lanes, long after the
    // feed has read them).
    wire [4:0] h_nseg  = hold_end[2] ? 5'd2 : 5'd1;
    wire ys_feed  = ys_wait && (ys_cnt == 5'd0) && !rq_busy &&
                    ({1'b0, inflight} + h_nseg <= {1'b0, seg_space});
    wire do_pop   = busy && !df_empty && can_take && !ys_wait &&
                    (po ? pb_free : ({1'b0, inflight} + d_nseg <= {1'b0, seg_space}));
    wire seg_push;

    always @(*) pop_row = do_pop;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            df_wp <= 0; df_rp <= 0;
            dg <= 0; dp <= 0; dr <= 0; dt <= 0; d_gaddr <= 0; d_rowaddr <= 0;
            d_lastg <= 1'b0; d_xslot <= 0;
            hold <= 0; hold_addr <= 0; hold_nb <= 0; hold_g <= 0; hold_end <= 0;
            hold_xb <= 0; hold_xwa <= 0;
            rq_busy <= 1'b0; rq_j <= 0; inflight <= 0;
            d_tb <= 0; hold_bi <= 0; hold_lg <= 1'b0;
            hold_p <= 0; hold_r0 <= 1'b0; hold_rl <= 1'b0;
            pb_free_r <= 1'b1; tb_chg <= 1'b0;
            hold_ys <= 1'b0; ys_wait <= 1'b0; ys_cnt <= 0;
        end else begin
            pb_free_r <= ({1'b0, e_t} + 8'd25 >= {1'b0, d_tb});
            tb_chg    <= 1'b0;
            if (cap2_v) df_wp <= df_wp + 7'd1;
            // (P_OUTER: the drain does not write to the writer, the packer does)
            if (!po)
                inflight <= inflight + ((do_pop && d_keep && !ab && !ny) ? d_nseg[3:0] : ys_feed ? h_nseg[3:0] : 4'd0)
                                     - (seg_valid ? 4'd1 : 4'd0);
            if (start) begin
                df_wp <= 0; df_rp <= 0;
                dg <= 0; dp <= 0; dr <= 0; dt <= 0; d_tb <= 0;
                pb_free_r <= 1'b1;               // e_t, d_tb both 0
                d_lastg <= (ng_in == 10'd1);
                d_gaddr <= cfg_y_addr; d_rowaddr <= cfg_y_addr;
                d_xslot <= yxbb_in ? 12'd3072 : 12'd0;
                rq_busy <= 1'b0; rq_j <= 0;
                hold_ys <= 1'b0; ys_wait <= 1'b0;
            end else begin
                if (ys_cnt != 5'd0) ys_cnt <= ys_cnt - 5'd1;
                if (do_pop && ys && (dt == M - 7'd1)) begin
                    ys_wait <= 1'b1;
                    ys_cnt  <= 5'd24;
                end
                if (rq_busy) begin
                    rq_j <= rq_j + 3'd1;
                    if (rq_j == hold_end) rq_busy <= 1'b0;
                end
                if (ys_feed) begin           // (never with do_pop)
                    ys_wait   <= 1'b0;
                    hold_ys   <= 1'b1;
                    hold_addr <= cfg_ys_addr + {18'd0, hold_g, 4'd0};
                    rq_busy   <= 1'b1;
                    rq_j      <= 3'd0;
                end
                if (do_pop) begin
                    hold_ys <= 1'b0;
                    df_rp <= df_rp + 7'd1;
                    hold      <= df_head;
                    hold_addr <= d_rowaddr;
                    hold_nb   <= d_nb;
                    hold_g    <= dg;
                    hold_xb   <= dr;
                    hold_xwa  <= d_xslot + {dg, 2'b00};
                    hold_end  <= d_two ? 3'd7 : 3'd3;
                    hold_bi   <= {dp[0], dr, dg[3:0]};
                    hold_lg   <= d_lastg;
                    hold_p    <= dp;
                    hold_r0   <= (dr == 5'd0);
                    hold_rl   <= (dt == M - 7'd1);
                    if (d_keep) begin
                        rq_busy <= 1'b1;
                        rq_j    <= 3'd0;
                    end
                    // advance: P_OUTER (p, g, r), else (g, p, r)
                    if (po) begin
                        if (dr == R - 1) begin
                            dr <= 0;
                            if (d_lastg) begin
                                dg <= 0;
                                d_lastg <= (NG == 10'd1);
                                dp <= dp + 3'd1;
                                d_tb <= d_tb + 7'd25;
                                tb_chg <= 1'b1;
                                dt <= d_tb + 7'd25;
                            end else begin
                                dg <= dg + 10'd1;
                                d_lastg <= (dg == NG - 10'd2);
                                dt <= d_tb;
                            end
                        end else begin
                            dr <= dr + 5'd1;
                            dt <= dt + 7'd1;
                        end
                    end else if (dr == R - 1) begin
                        dr <= 0;
                        if (dp == NP - 3'd1) begin
                            dp <= 0; dt <= 0;
                            d_xslot <= yx0;
                            dg <= dg + 10'd1;
                            d_lastg <= (dg == NG - 10'd2);
                            d_gaddr   <= d_gaddr + {27'd0, GW};
                            d_rowaddr <= d_gaddr + {27'd0, GW};
                        end else begin
                            dp <= dp + 3'd1;
                            dt <= dt + 7'd1;
                            d_xslot <= d_xslot + {1'b0, NWT};
                            d_rowaddr <= d_rowaddr + cfg_y_stride;
                        end
                    end else begin
                        dr <= dr + 5'd1;
                        dt <= dt + 7'd1;
                        d_rowaddr <= d_rowaddr + cfg_y_stride;
                    end
                end
            end
        end
    end

    // feed stage: bias read issued now, data next cycle. Step j feeds
    //   packed: DSP j's LO (channel 16g+2j) and HI (16g+2j+1)
    //   plain : DSP 2j and 2j+1 (channels 8g+2j, 8g+2j+1)
    reg        f_valid;
    reg [ 1:0] f_j;
    reg [31:0] f_acc0, f_acc1;
    reg        mq_push;
    reg [31:0] mq_push_addr;
    reg [ 3:0] mq_push_nb;
    reg [ 4:0] mq_push_xb;
    reg [11:0] mq_push_xwa;
    reg [ 9:0] mq_push_bi;
    reg        mq_push_lg;
    reg        mq_push_ys;
    reg        f_ys;
    reg [12:0] mq_push_nz;   // sparse mask: {g, p, r0, rl, second segment}
    wire [CW-1:0] fe   = hold[CW*rq_j +: CW];
    wire [  11:0] fe_c = fe[55:44];
    wire [  31:0] fe_lo = {{4{fe_c[11]}}, fe_c, fe[15:0]};                    // c*2^16 + p[15:0]
    wire [  31:0] fe_hi = {{4{fe[43]}}, fe[43:16]} - {{20{fe_c[11]}}, fe_c};  // p[43:16] - c
    wire [  31:0] pl0  = hold[CW*{rq_j[1:0], 1'b0} +: 32];
    wire [  31:0] pl1  = hold[CW*{rq_j[1:0], 1'b1} +: 32];
    wire [   4:0] nb_hi = hold_nb - 5'd8;
    wire [   3:0] seg_nb = !pk ? hold_nb[3:0] :
                           rq_j[2] ? nb_hi[3:0] : (hold_nb[4:3] != 2'd0 ? 4'd8 : hold_nb[3:0]);
    // Y_SUM: per channel of the group, entry {segment, step} (lane 0 / lane 1)
    (* ram_style = "distributed" *) reg [15:0] ysa0 [0:7];
    (* ram_style = "distributed" *) reg [15:0] ysa1 [0:7];
    wire [15:0] ys_r0 = ysa0[rq_j], ys_r1 = ysa1[rq_j];
    wire [31:0] ys_s0 = {{16{ys_r0[15]}}, ys_r0} << ys_ps;
    wire [31:0] ys_s1 = {{16{ys_r1[15]}}, ys_r1} << ys_ps;
    always @(posedge clk) begin
        f_valid <= rq_busy;
        f_j     <= rq_j[1:0];
        f_acc0  <= hold_ys ? ys_s0 : pk ? fe_lo : pl0;
        f_acc1  <= hold_ys ? ys_s1 : pk ? fe_hi : pl1;
        f_ys    <= hold_ys;
        mq_push_ys   <= hold_ys;
        mq_push      <= rq_busy && (rq_j[1:0] == 2'd3);
        mq_push_addr <= hold_addr + {28'd0, rq_j[2], 3'd0};
        mq_push_nb   <= seg_nb;
        mq_push_xb   <= hold_xb;
        mq_push_xwa  <= hold_xwa + {10'd0, rq_j[2], 1'b0};   // second segment: +2 words
        mq_push_bi   <= hold_bi;    // P_OUTER (plain: one segment per row)
        mq_push_lg   <= hold_lg;
        mq_push_nz   <= {hold_g[6:0], hold_p, hold_r0, hold_rl, rq_j[2]};
    end
    // bias of channel n is in bank n%2 at n/2 = 8g + j (packed), 4g + j (plain)
    // (P_OUTER: no bias; the emitter reads the pass buffer, entry e_bi)
    wire [9:0] e_bi;
    always @(*) bb_ra = po ? {1'b0, e_bi} :
                        pk ? {hold_g[7:0], rq_j} : {hold_g[8:0], rq_j[1:0]};

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin bw_v1 <= 1'b0; bw_v2 <= 1'b0; end
        else        begin bw_v1 <= rq_busy && ab; bw_v2 <= bw_v1; end
    always @(posedge clk) begin bw_a1 <= bb_ra; bw_a2 <= bw_a1; end

    wire [31:0] bias0 = f_ys ? cfg_ys_add : has_bias ? bb_rd0 : 32'd0;
    wire [31:0] bias1 = f_ys ? cfg_ys_add : has_bias ? bb_rd1 : 32'd0;

    wire       q0_v, q1_v;
    wire [7:0] q0, q1;
    wire [1:0] q0_j, q1_j;
    npu_requant #(.TAGW(2)) u_rq0 (
        .clk(clk), .in_valid(f_valid), .in_sel(f_ys), .in_acc(f_acc0), .in_bias(bias0), .in_tag(f_j),
        .mult(cfg_mult), .lshift(ls), .rshift(rs), .zp(cfg_zp),
        .act_min(cfg_act_min), .act_max(cfg_act_max),
        .mult2(cfg_ys_mult), .lshift2(ys_ls), .rshift2(ys_rs), .zp2(cfg_ys_zp),
        .act_min2(-32'sd128), .act_max2(32'sd127),
        .s1_v(bw_d0), .out_valid(q0_v), .out_q(q0), .out_tag(q0_j));
    npu_requant #(.TAGW(2)) u_rq1 (
        .clk(clk), .in_valid(f_valid), .in_sel(f_ys), .in_acc(f_acc1), .in_bias(bias1), .in_tag(f_j),
        .mult(cfg_mult), .lshift(ls), .rshift(rs), .zp(cfg_zp),
        .act_min(cfg_act_min), .act_max(cfg_act_max),
        .mult2(cfg_ys_mult), .lshift2(ys_ls), .rshift2(ys_rs), .zp2(cfg_ys_zp),
        .act_min2(-32'sd128), .act_max2(32'sd127),
        .s1_v(bw_d1), .out_valid(q1_v), .out_q(q1), .out_tag(q1_j));

    // segment metadata queue (rows inside the requant pipeline)
    reg [31:0] mq_addr [0:7];
    reg [ 3:0] mq_nb   [0:7];
    reg [ 4:0] mq_xb   [0:7];
    reg [11:0] mq_xwa  [0:7];
    reg [ 9:0] mq_bi   [0:7];
    reg        mq_lg   [0:7];
    reg        mq_ys   [0:7];
    reg [12:0] mq_nz   [0:7];
    reg [ 2:0] mq_wp, mq_rp;
    reg [47:0] col;
    assign seg_push = q0_v && (q0_j == 2'd3);
    always @(posedge clk) begin
        if (mq_push) begin
            mq_addr[mq_wp] <= mq_push_addr;
            mq_nb[mq_wp]   <= mq_push_nb;
            mq_xb[mq_wp]   <= mq_push_xb;
            mq_xwa[mq_wp]  <= mq_push_xwa;
            mq_bi[mq_wp]   <= mq_push_bi;
            mq_lg[mq_wp]   <= mq_push_lg;
            mq_ys[mq_wp]   <= mq_push_ys;
            mq_nz[mq_wp]   <= mq_push_nz;
        end
    end

    // the head of the queue describes the values in q0 / q1 (it was pushed at
    // least 5 cycles before the segment's first value comes out)
    wire       h_ys = mq_ys[mq_rp];
    wire [3:0] h_nb = mq_nb[mq_rp];

    // Y_SUM accumulators (a row's first step comes 4 cycles or more after the
    // same entry's last update) and the smallest / largest Y
    reg        a_v, a_ys, a_first, a_l0, a_l1;
    reg [ 2:0] a_i;
    reg signed [7:0] a_q0, a_q1;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) a_v <= 1'b0;
        else        a_v <= q0_v && !h_ys && !ab;   // ACC_BIAS writes no Y
    always @(posedge clk) begin
        a_q0    <= q0;
        a_q1    <= q1;
        a_i     <= {mq_nz[mq_rp][0], q0_j};
        a_first <= (mq_nz[mq_rp][5:3] == 3'd0) && mq_nz[mq_rp][2];   // token 0
        a_l0    <= ({1'b0, q0_j, 1'b0} < h_nb);
        a_l1    <= ({1'b0, q0_j, 1'b1} < h_nb);
        if (a_v) begin
            ysa0[a_i] <= (a_first ? 16'd0 : ysa0[a_i]) + {{8{a_q0[7]}}, a_q0};
            ysa1[a_i] <= (a_first ? 16'd0 : ysa1[a_i]) + {{8{a_q1[7]}}, a_q1};
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_min <= 8'sd127; y_max <= -8'sd128;
        end else if (start) begin
            y_min <= 8'sd127; y_max <= -8'sd128;
        end else if (a_v) begin
            if (a_l1 && a_q1 < a_q0) begin
                if (a_q1 < y_min) y_min <= a_q1;
                if (a_q0 > y_max) y_max <= a_q0;
            end else begin
                if (a_l0 && a_q0 < y_min) y_min <= a_q0;
                if (a_l1 ? (a_q1 > y_max) : (a_l0 && a_q0 > y_max)) y_max <= a_l1 ? a_q1 : a_q0;
            end
        end
    end

    // Y_XBANK: each segment's words to the X bank, one per cycle: word 0 at
    // once, word 1 (bytes 4..7) in the next cycle if the segment has them.
    // Segments are at least 4 cycles apart, so one word waits at most.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dx_v <= 1'b0; dx_p <= 1'b0; dx_bank <= 0; dx_wa <= 0; dx_wd <= 0; dx_wd1 <= 0; dx_nz <= 0; dx_w1 <= 1'b0;
        end else begin
            dx_v <= 1'b0;
            if (seg_push && yxc && !h_ys) begin
                dx_nz   <= mq_nz[mq_rp];
                dx_v    <= 1'b1;
                dx_bank <= mq_xb[mq_rp];
                dx_wa   <= mq_xwa[mq_rp];
                dx_wd   <= col[31:0];
                dx_wd1  <= {q1, q0, col[47:32]};
                dx_p    <= mq_nb[mq_rp] > 4'd4;
                dx_w1   <= 1'b0;
            end else if (dx_p) begin
                dx_v  <= 1'b1;
                dx_wa <= dx_wa + 12'd1;
                dx_wd <= dx_wd1;
                dx_p  <= 1'b0;
                dx_w1 <= 1'b1;
            end
        end
    end

    // sparse mask of Y (npu_sparse.v), one cycle after dx_*
    reg         nz_v, nz_gl;
    reg  [ 3:0] nz_b;
    reg  [12:0] nz_i;
    reg         nz_w0;
    wire        sp_bbusy;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) nz_v <= 1'b0; else nz_v <= dx_v && yxb;
    integer nb;
    always @(posedge clk) begin
        for (nb = 0; nb < 4; nb = nb + 1) nz_b[nb] <= (dx_wd[8*nb +: 8] != cfg_zp[7:0]);
        nz_i  <= dx_nz;
        nz_w0 <= dx_w1;
        nz_gl <= (dx_nz[12:6] == NG[6:0] - 7'd1);
    end
    // LayerNorm output against the reference row: two registers
    (* ram_style = "distributed" *) reg [31:0] refc [0:127];   // same contents as refm
    always @(posedge clk) if (ref_we) refc[ref_a] <= ref_d;
    reg         ea_v, ea_r0, eb_v, eb_r0;
    reg  [ 6:0] ea_w, eb_w;
    reg  [ 2:0] ea_p, eb_p;
    reg  [31:0] ea_d, ea_ref;
    reg  [ 3:0] eb_b;
    integer eb;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin ea_v <= 1'b0; eb_v <= 1'b0; end
        else begin ea_v <= ext_xb_v && ext_xb_ref; eb_v <= ea_v; end
    always @(posedge clk) begin
        ea_w <= ext_xb_w; ea_p <= ext_xb_p; ea_r0 <= ext_xb_r0; ea_d <= ext_xb_wd;
        ea_ref <= refc[ext_xb_w];
        eb_w <= ea_w; eb_p <= ea_p; eb_r0 <= ea_r0;
        for (eb = 0; eb < 4; eb = eb + 1) eb_b[eb] <= (ea_d[8*eb +: 8] != ea_ref[8*eb +: 8]);
    end
    npu_sparse u_sp (
        .clk(clk), .rst_n(rst_n),
        .b_start(start && yxb_in), .nz_v(nz_v), .nz_g(nz_i[12:6]), .nz_w({nz_i[0], nz_w0}),
        .nz_p(nz_i[5:3]), .nz_r0(nz_i[2]), .nz_rl(nz_i[1]), .nz_gl(nz_gl), .nz_b(nz_b),
        .cfg_gap(cfg_gap), .b_busy(sp_bbusy),
        .rl_ra(sr_i[9:0]), .rl_q(sr_q), .rl_n(sr_n),
        .r_v(eb_v), .r_w(eb_w), .r_p(eb_p), .r_r0(eb_r0), .r_b(eb_b),
        .s_start(start && (sp_in || rf_in)), .s_nw(cfg_k[11:4]), .s_np(NP), .s_ref(rf_in),
        .k_v(sk_v), .k_k(sk_k), .k_first(sk_first), .k_last(sk_last), .k_take(sk_take)
    );

    // ------------------------------------------------------------------
    // P_OUTER emitter: reads finished rows back from the pass buffer in
    // order (t, g), one 8-byte piece every second cycle at most, into the
    // packer. Row t may be read once its last group is in (b_rows > t).
    // Piece register: pc_v / pc_ph (0: flush step, 1: merge step); the RAM
    // data of a piece arrives in the cycle after its issue (pc_fresh).
    // ------------------------------------------------------------------
    reg        pw_lg;          // pass buffer write: the row's last group
    reg [ 6:0] b_rows;         // rows complete in the pass buffer
    // pw_v sets bb_we, and the RAM writes one cycle later: count the row
    // only then, so the emitter never reads an entry in its write cycle
    reg        pw_row;
    reg [ 4:0] e_r;            // row in pass
    reg        e_p0;           // pass parity
    reg [ 3:0] e_g;            // group
    reg [31:0] e_row;          // y + e_t * ys
    reg        pc_v, pc_ph, pc_fresh;
    reg [31:0] pc_addr;
    reg [ 3:0] pc_nb;
    reg [63:0] pc_d;
    // packer: the open aligned word (bytes pa_lo..pa_hi valid, at their place)
    reg        pa_v;
    reg [28:0] pa_aw;          // byte address >> 3
    reg [ 2:0] pa_lo, pa_hi;
    reg [63:0] pa_d;

    assign e_bi = {e_p0, e_r, e_g};
    wire        e_done = (e_t == M);
    wire        wr_ok  = (seg_space > {3'd0, seg_valid});

    // merge step of the piece in pc_*
    wire [ 2:0] k_off  = pc_addr[2:0];
    wire [28:0] k_aw   = pc_addr[31:3];
    wire [ 3:0] k_end  = {1'b0, k_off} + pc_nb - 4'd1;           // 0..14
    wire        k_cont = pa_v && (pa_aw == k_aw) && (k_off == pa_hi + 3'd1);
    wire [127:0] k_rot = {64'd0, pc_d} << {k_off, 3'b000};
    wire        k_reach = (k_end >= 4'd7);                       // word complete
    wire [ 2:0] k_lo   = pa_v ? pa_lo : k_off;
    reg  [63:0] k_md;                                            // merged word
    integer kb;
    always @(*)
        for (kb = 0; kb < 8; kb = kb + 1)
            k_md[8*kb +: 8] = (kb >= k_off && kb <= k_end) ? k_rot[8*kb +: 8] :
                              (pa_v ? pa_d[8*kb +: 8] : 8'd0);

    wire ph0_flush = pc_v && !pc_ph && pa_v && !k_cont;          // acc not continued
    wire fin_flush = !pc_v && e_done && pa_v;                    // last bytes
    wire ph1_go    = pc_v && pc_ph && (!k_reach || wr_ok);
    wire e_issue   = po && busy && !e_done && (e_t < b_rows) && (!pc_v || ph1_go);
    // one segment per cycle at most: flush the open word, or the merged one
    wire        o_fl  = ph0_flush || fin_flush;
    wire        o_v   = o_fl ? wr_ok : (pc_v && pc_ph && k_reach && wr_ok);
    // The segment's fields are selected by the merge step (registers) rather
    // than by o_fl (timing, 105 MHz: o_fl comes from the 29-bit address
    // compare k_cont). Same values whenever o_v: in the merge step o_fl is 0;
    // outside it o_v needs o_fl.
    wire        o_mg  = pc_v && pc_ph;
    wire [ 2:0] o_lo  = o_mg ? k_lo : pa_lo;
    wire [28:0] o_aw  = o_mg ? k_aw : pa_aw;
    wire [ 3:0] o_nb  = o_mg ? 4'd8 - {1'b0, k_lo} : {1'b0, pa_hi} - {1'b0, pa_lo} + 4'd1;
    wire [63:0] o_d   = (o_mg ? k_md : pa_d) >> {o_lo, 3'b000};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            b_rows <= 0; e_t <= 0; e_r <= 0; e_p0 <= 1'b0; e_g <= 0; e_row <= 0;
            pc_v <= 1'b0; pc_ph <= 1'b0; pc_fresh <= 1'b0; pc_addr <= 0; pc_nb <= 0; pc_d <= 0;
            pa_v <= 1'b0; pa_aw <= 0; pa_lo <= 0; pa_hi <= 0; pa_d <= 0;
            pw_row <= 1'b0;
        end else if (start) begin
            pw_row <= 1'b0;
            b_rows <= 0; e_t <= 0; e_r <= 0; e_p0 <= 1'b0; e_g <= 0; e_row <= cfg_y_addr;
            pc_v <= 1'b0; pc_ph <= 1'b0; pc_fresh <= 1'b0;
            pa_v <= 1'b0;
        end else begin
            pw_row <= pw_v && pw_lg;
            if (pw_row) b_rows <= b_rows + 7'd1;
            pc_fresh <= e_issue;
            if (pc_fresh) pc_d <= {bb_rd1, bb_rd0};
            // flush step / final flush: the open word goes out
            if (o_fl && wr_ok) pa_v <= 1'b0;
            if (ph0_flush && wr_ok) pc_ph <= 1'b1;
            else if (pc_v && !pc_ph && !ph0_flush) pc_ph <= 1'b1;
            // merge step
            if (ph1_go) begin
                pc_v  <= 1'b0;
                pc_ph <= 1'b0;
                if (k_end[3]) begin                 // spills into the next word
                    pa_v  <= 1'b1;
                    pa_aw <= k_aw + 29'd1;
                    pa_lo <= 3'd0;
                    pa_hi <= k_end[2:0];
                    pa_d  <= k_rot[127:64];
                end else if (k_reach) begin         // ends at byte 7: sent
                    pa_v  <= 1'b0;
                end else begin
                    pa_v  <= 1'b1;
                    pa_aw <= k_aw;
                    pa_lo <= k_lo;
                    pa_hi <= k_end[2:0];
                    pa_d  <= k_md;
                end
            end
            // issue the next piece (also in the cycle its predecessor merges)
            if (e_issue) begin
                pc_v    <= 1'b1;
                pc_ph   <= 1'b0;
                pc_addr <= e_row + {25'd0, e_g, 3'b000};
                pc_nb   <= (e_g == NG[3:0] - 4'd1) ? last_nc[3:0] : 4'd8;
                if (e_g == NG[3:0] - 4'd1) begin
                    e_g   <= 0;
                    e_t   <= e_t + 7'd1;
                    e_row <= e_row + cfg_y_stride;
                    if (e_r == R - 1) begin
                        e_r  <= 0;
                        e_p0 <= !e_p0;
                    end else begin
                        e_r <= e_r + 5'd1;
                    end
                end else begin
                    e_g <= e_g + 4'd1;
                end
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mq_wp <= 0; mq_rp <= 0; col <= 0;
            seg_valid <= 1'b0; seg_addr <= 0; seg_nbytes <= 0; seg_data <= 0;
            pw_v <= 1'b0; pw_bi <= 0; pw_d <= 0; pw_lg <= 1'b0;
        end else begin
            seg_valid <= 1'b0;
            pw_v <= 1'b0;
            if (mq_push) mq_wp <= mq_wp + 3'd1;
            if (q0_v) begin
                case (q0_j)
                    2'd0: col[15:0]  <= {q1, q0};
                    2'd1: col[31:16] <= {q1, q0};
                    2'd2: col[47:32] <= {q1, q0};
                    default: ;
                endcase
            end
            if (seg_push) begin
                if (po) begin
                    // P_OUTER: into the pass buffer
                    pw_v  <= 1'b1;
                    pw_bi <= mq_bi[mq_rp];
                    pw_lg <= mq_lg[mq_rp];
                    pw_d  <= {q1, q0, col};
                end else if (!ab && (!ny || h_ys)) begin
                    seg_valid  <= 1'b1;
                    seg_addr   <= mq_addr[mq_rp];
                    seg_nbytes <= mq_nb[mq_rp];
                    seg_data   <= {q1, q0, col};
                end
                mq_rp <= mq_rp + 3'd1;
            end
            // P_OUTER: the packer's segments
            if (po && o_v) begin
                seg_valid  <= 1'b1;
                seg_addr   <= {o_aw, o_lo};
                seg_nbytes <= o_nb;
                seg_data   <= o_d;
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
            has_bias <= 0; wtrans <= 0; pk <= 0; M <= 0; K <= 0; N <= 0; KW <= 0; NG <= 0;
            NWT <= 0; NP <= 0; GW <= 0; last_nc <= 0; ls <= 0; rs <= 0; xo <= 0; wo <= 0;
            xrb <= 1'b0; yxb <= 1'b0; po <= 1'b0; sp <= 1'b0; rf <= 1'b0; sk <= 1'b0; yxc <= 1'b0; yx0 <= 0;
            ab <= 1'b0; ny <= 1'b0; ys <= 1'b0; ys_ps <= 0; ys_ls <= 0; ys_rs <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy     <= 1'b1;
                fin_cnt  <= 0;
                has_bias <= cfg_flags[0];
                wtrans   <= cfg_flags[1];
                pk       <= pk_in;
                M  <= m_in;
                K  <= cfg_k[11:0];
                N  <= n_in;
                KW <= (cfg_k[11:0] + 12'd3) >> 2;
                NG <= pk_in ? (n_in + 13'd15) >> 4 : (n_in + 13'd7) >> 3;
                NWT <= (n_in + 13'd3) >> 2;
                NP <= (m_in > 7'd100) ? 3'd5 : (m_in > 7'd75) ? 3'd4 :
                      (m_in > 7'd50)  ? 3'd3 : (m_in > 7'd25) ? 3'd2 : 3'd1;
                GW <= pk_in ? 5'd16 : 5'd8;
                last_nc <= pk_in ? {1'b0, n_in[3:0] - 4'd1} + 5'd1
                                 : {2'b0, n_in[2:0] - 3'd1} + 5'd1;
                ls <= $signed(cfg_shift) > 0 ? cfg_shift[5:0] : 6'd0;
                rs <= $signed(cfg_shift) > 0 ? 6'd0 : (6'd0 - cfg_shift[5:0]);
                xo <= cfg_x_off[8:0];
                wo <= cfg_w_off[8:0];
                xrb <= xrb_in;
                yxb <= yxb_in;
                yxc <= yxb_in || yxbb_in;
                yx0 <= yxbb_in ? 12'd3072 : 12'd0;
                sp  <= sp_in;
                rf  <= rf_in;
                sk  <= sp_in || rf_in;
                po  <= po_in;
                ab    <= cfg_flags[11] && pk_in;
                ny    <= cfg_flags[14] && pk_in;
                ys    <= cfg_flags[8] && pk_in;
                ys_ps <= cfg_flags[10:9];
                ys_ls <= $signed(cfg_ys_shift) > 0 ? cfg_ys_shift[5:0] : 6'd0;
                ys_rs <= $signed(cfg_ys_shift) > 0 ? 6'd0 : (6'd0 - cfg_ys_shift[5:0]);
            end else if (busy) begin
                // finished: every tile issued, every row drained and written
                if (sq_fin && !c_valid && credits == FD && df_empty && !rq_busy &&
                    !f_valid && inflight == 0 && !seg_valid && !dx_v && !dx_p && !nz_v && !sp_bbusy && !ys_wait &&
                    (mq_wp == mq_rp) && !mq_push &&
                    wr_idle && rd_idle &&
                    (!po || (e_done && !pc_v && !pa_v && !pw_v && !pw_row)) &&
                    (rqs == RQ_DONE) && !rq_valid) begin
                    // a few cycles of margin for the last write to reach the writer
                    fin_cnt <= fin_cnt + 4'd1;
                    if (fin_cnt == 4'd3) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                    end
                end else begin
                    fin_cnt <= 0;
                end
            end
        end
    end
endmodule

`timescale 1ns / 1ps
// =============================================================================
// npu_gemm.v -- int8 GEMM engine with TFLM-exact requantization
//
//   Y[t, n] = clamp(MBQM(sum_k (X[t,k]+xo)(W(n,k)+wo) + bias[n]) + zp)
//
// Array: R=25 rows (tokens) x C=8 columns (output channels) = 200 DSP MACs.
// One "tile" = 25 rows x 8 columns, K cycles (one k per cycle).
// Order: for group g (8 columns) { for pass p (25 rows) { tile } }.
//
// Buffers
//   X  : 25 banks (bank r = token t%25), slot j = t/25 at j*KW (KW = ceil(K/4))
//   W  : 8 banks (bank c = column n%8)
//          normal : group g at (g%2)*512, double-buffered, streamed per group
//          trans  : group g at g*KW, whole matrix loaded up front
//   B  : bias, 2 banks (n%2), 2048 deep each
//
// Systolic skew: W values flow down the rows with one register per row; row r
// reads its X bank r cycles later, so rows finish on consecutive cycles. Each
// finished row (8 x int32) goes into a 64-deep drain FIFO, then through two
// requant lanes (4 cycles/row) and out to the AXI writer as an 8-byte segment.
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
    localparam R = 25;
    localparam C = 8;
    localparam FD = 64;           // drain FIFO depth (rows)

    localparam TAG_B = 3'd0, TAG_X = 3'd1, TAG_W = 3'd2, TAG_WT = 3'd3;

    // ------------------------------------------------------------------
    // op setup
    // ------------------------------------------------------------------
    reg        busy;
    reg        has_bias, wtrans;
    reg [ 6:0] M;          // 1..125
    reg [11:0] K;          // 25..2048
    reg [12:0] N;          // 1..4096
    reg [ 9:0] KW;         // ceil(K/4)  (<= 512)
    reg [ 9:0] NG;         // ceil(N/8)  (<= 512)
    reg [10:0] NWT;        // ceil(N/4)  words per transposed W row
    reg [ 2:0] NP;         // ceil(M/25) (1..5)
    reg [ 3:0] last_nc;    // columns in the last group (1..8)
    reg [ 5:0] ls, rs;
    reg [ 8:0] xo, wo;     // offsets (9-bit signed)

    wire [12:0] n_in = cfg_n[12:0];
    wire [ 6:0] m_in = cfg_m[6:0];

    // ------------------------------------------------------------------
    // request generator
    // ------------------------------------------------------------------
    localparam RQ_IDLE = 3'd0, RQ_BIAS = 3'd1, RQ_X = 3'd2, RQ_W = 3'd3, RQ_WT = 3'd4, RQ_DONE = 3'd5;
    reg [ 2:0] rqs;
    reg [11:0] rq_cnt;     // rows (X), k (WT)
    reg [ 9:0] rq_g;       // group (W)
    reg [ 3:0] rq_c;       // column in group (W)
    reg [31:0] rq_ptr;
    reg [ 9:0] g_cdone;    // groups whose tiles have all been issued

    wire       rq_fire = rq_valid && rq_ready;
    wire [3:0] rq_ncols = (rq_g == NG - 10'd1) ? last_nc : 4'd8;
    // W group g may be requested once group g-2 has been fully consumed
    wire       rq_w_ok = (rq_g < g_cdone + 10'd2);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rqs <= RQ_IDLE; rq_valid <= 1'b0; rq_addr <= 0; rq_len <= 0; rq_tag <= 0;
            rq_cnt <= 0; rq_g <= 0; rq_c <= 0; rq_ptr <= 0;
        end else begin
            if (rq_fire) rq_valid <= 1'b0;
            case (rqs)
                RQ_IDLE: if (start) begin
                    rq_cnt <= 0; rq_g <= 0; rq_c <= 0;
                    rq_ptr <= cfg_x_addr;
                    if (cfg_flags[0]) begin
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
                    if (rq_cnt == {5'd0, M}) begin
                        rq_cnt <= 0;
                        rq_ptr <= cfg_w_addr;
                        rqs <= wtrans ? RQ_WT : RQ_W;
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
                        rqs <= RQ_DONE;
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
                        rqs <= RQ_DONE;
                    end else if (rq_w_ok) begin
                        rq_valid <= 1'b1;
                        rq_addr  <= rq_ptr;
                        rq_len   <= {8'd0, K};
                        rq_tag   <= TAG_W;
                        rq_ptr   <= rq_ptr + cfg_w_stride;
                        if (rq_c == rq_ncols - 4'd1) begin
                            rq_c <= 0;
                            rq_g <= rq_g + 10'd1;
                        end else begin
                            rq_c <= rq_c + 4'd1;
                        end
                    end
                end
                RQ_DONE: if (!rq_valid && !busy) rqs <= RQ_IDLE;
                default: rqs <= RQ_IDLE;
            endcase
        end
    end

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
    reg [ 3:0] lw_c;
    reg [ 9:0] lw_g;       // groups completed
    // W transposed
    reg [10:0] lt_i;       // word in row
    reg [11:0] lt_k;       // row (k)
    reg [ 9:0] lt_gb;      // group base (g*KW)
    reg        lt_done;

    wire [3:0] lw_ncols = (lw_g == NG - 10'd1) ? last_nc : 4'd8;
    wire       x_ready  = (lx_rows == M);

    // buffer write ports
    reg  [ 3:0] xb_we   [0:R-1];
    // write port shared by the 25 X banks: replicate to shorten the routes
    (* max_fanout = 8 *) reg  [11:0] xb_wa;
    (* max_fanout = 8 *) reg  [31:0] xb_wd;
    reg  [ 3:0] wb_we   [0:C-1];
    reg  [ 9:0] wb_wa;
    reg  [31:0] wb_wd   [0:C-1];
    reg         bb_we0, bb_we1;
    reg  [10:0] bb_wa;
    reg  [31:0] bb_wd;

    integer li;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lb_n2 <= 0; lb_odd <= 0;
            lx_i <= 0; lx_r <= 0; lx_base <= 0; lx_rows <= 0;
            lw_i <= 0; lw_c <= 0; lw_g <= 0;
            lt_i <= 0; lt_k <= 0; lt_gb <= 0; lt_done <= 1'b0;
            for (li = 0; li < R; li = li + 1) xb_we[li] <= 4'd0;
            for (li = 0; li < C; li = li + 1) begin wb_we[li] <= 4'd0; wb_wd[li] <= 0; end
            xb_wa <= 0; xb_wd <= 0; wb_wa <= 0;
            bb_we0 <= 1'b0; bb_we1 <= 1'b0; bb_wa <= 0; bb_wd <= 0;
        end else begin
            for (li = 0; li < R; li = li + 1) xb_we[li] <= 4'd0;
            for (li = 0; li < C; li = li + 1) wb_we[li] <= 4'd0;
            bb_we0 <= 1'b0; bb_we1 <= 1'b0;
            if (start) begin
                lb_n2 <= 0; lb_odd <= 0;
                lx_i <= 0; lx_r <= 0; lx_base <= 0; lx_rows <= 0;
                lw_i <= 0; lw_c <= 0; lw_g <= 0;
                lt_i <= 0; lt_k <= 0; lt_gb <= 0; lt_done <= 1'b0;
            end else if (rd_valid) begin
                case (rd_tag)
                    TAG_B: begin
                        bb_wa <= lb_n2[10:0];
                        bb_wd <= rd_data;
                        bb_we0 <= !lb_odd;
                        bb_we1 <= lb_odd;
                        lb_odd <= !lb_odd;
                        if (lb_odd) lb_n2 <= lb_n2 + 12'd1;
                    end
                    TAG_X: begin
                        xb_we[lx_r] <= 4'hF;
                        xb_wa <= lx_base + {2'd0, lx_i};
                        xb_wd <= rd_data;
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
                        wb_we[lw_c[2:0]] <= 4'hF;
                        wb_wa <= {lw_g[0], 9'd0} + lw_i;
                        wb_wd[lw_c[2:0]] <= rd_data;
                        if (lw_i == KW - 10'd1) begin
                            lw_i <= 0;
                            if (lw_c == lw_ncols - 4'd1) begin
                                lw_c <= 0;
                                lw_g <= lw_g + 10'd1;
                            end else begin
                                lw_c <= lw_c + 4'd1;
                            end
                        end else begin
                            lw_i <= lw_i + 10'd1;
                        end
                    end
                    TAG_WT: begin
                        // word lt_i holds columns 4*lt_i .. 4*lt_i+3 of row lt_k
                        for (li = 0; li < 4; li = li + 1) begin
                            wb_we[{lt_i[0], li[1:0]}] <= 4'b0001 << lt_k[1:0];
                            wb_wd[{lt_i[0], li[1:0]}] <= {4{rd_data[8*li +: 8]}};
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

    wire w_ready_g = wtrans ? lt_done : (lw_g > sq_g);
    wire tile_ok   = busy && !sq_run && !sq_fin && x_ready && w_ready_g && (credits >= R);

    // control word presented to row 0 (registered)
    reg        c_valid, c_first, c_last;
    reg [11:0] c_xaddr;
    reg [ 9:0] c_waddr;
    reg [ 1:0] c_sel;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sq_run <= 1'b0; sq_fin <= 1'b0; sq_g <= 0; sq_p <= 0; sq_k <= 0;
            sq_xbase <= 0; sq_wbase <= 0; credits <= FD; g_cdone <= 0;
            c_valid <= 1'b0; c_first <= 1'b0; c_last <= 1'b0;
            c_xaddr <= 0; c_waddr <= 0; c_sel <= 0;
        end else begin
            credits <= credits - (tile_ok ? 7'd25 : 7'd0) + (pop_row ? 7'd1 : 7'd0);
            c_valid <= 1'b0; c_first <= 1'b0; c_last <= 1'b0;
            if (start) begin
                sq_run <= 1'b0; sq_fin <= 1'b0; sq_g <= 0; sq_p <= 0; sq_k <= 0;
                sq_xbase <= 0; sq_wbase <= 0; g_cdone <= 0;
            end else if (tile_ok || sq_run) begin
                c_valid <= 1'b1;
                c_first <= (sq_k == 0);
                c_last  <= (sq_k == K - 12'd1);
                c_xaddr <= sq_xbase + {2'd0, sq_k[11:2]};
                c_waddr <= sq_wbase + sq_k[11:2];
                c_sel   <= sq_k[1:0];
                if (sq_k == K - 12'd1) begin
                    sq_run <= 1'b0;
                    sq_k   <= 0;
                    if (sq_p == NP - 3'd1) begin
                        sq_p <= 0;
                        sq_xbase <= 0;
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
    wire [31:0] wb_rd [0:C-1];
    genvar gc, gr;
    generate
        for (gc = 0; gc < C; gc = gc + 1) begin : g_wb
            npu_sdp_ram #(.DEPTH(1024), .AW(10)) u_wb (
                .clk(clk), .we(wb_we[gc]), .waddr(wb_wa), .wdata(wb_wd[gc]),
                .raddr(c_waddr), .rdata(wb_rd[gc]));
        end
    endgenerate

    wire [31:0] bb_rd0, bb_rd1;
    reg  [10:0] bb_ra;
    npu_sdp_ram #(.DEPTH(2048), .AW(11)) u_bb0 (
        .clk(clk), .we({4{bb_we0}}), .waddr(bb_wa), .wdata(bb_wd), .raddr(bb_ra), .rdata(bb_rd0));
    npu_sdp_ram #(.DEPTH(2048), .AW(11)) u_bb1 (
        .clk(clk), .we({4{bb_we1}}), .waddr(bb_wa), .wdata(bb_wd), .raddr(bb_ra), .rdata(bb_rd1));

    // ------------------------------------------------------------------
    // W path: bank read (S+1) -> byte select + offset (S+2) -> down the rows
    // X path (row r): control arrives at S+r, RAM data S+r+1, xv S+r+2
    // MAC: m at S+r+3, p at S+r+4 (row_done marks p final)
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

    // wvec[r] = 8 x 9-bit W values seen by row r
    wire [9*C-1:0] wvec [0:R-1];
    // ctl[r] = {valid, first, last, sel[1:0], xaddr[11:0]} seen by row r
    wire [16:0]    ctl  [0:R-1];
    // finished-row accumulators
    wire [32*C-1:0] rowvec [0:R-1];
    wire [R-1:0]    row_done;

    assign ctl[0] = {c_valid, c_first, c_last, c_sel, c_xaddr};

    generate
        for (gr = 0; gr < R; gr = gr + 1) begin : g_row
            // ---- W pipeline register for this row ----
            reg [9*C-1:0] wreg;
            if (gr == 0) begin : g_w0
                integer jc;
                always @(posedge clk)
                    for (jc = 0; jc < C; jc = jc + 1)
                        wreg[9*jc +: 9] <= sbyte(wb_rd[jc], w_sel1) + $signed(wo);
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

            // ---- X bank ----
            wire [31:0] xrd;
            npu_xbank u_xb (
                .clk(clk), .we(xb_we[gr][0]), .waddr(xb_wa), .wdata(xb_wd),
                .raddr(cxa), .rdata(xrd));

            reg [1:0] sel1;
            reg       v1, f1, l1, v2, f2, l2, v3, f3, l3;
            // d4 gates the 256-bit row capture: let synthesis replicate it
            (* max_fanout = 32 *) reg d4;
            reg signed [8:0] xv;
            always @(posedge clk) begin
                sel1 <= cs;
                v1 <= cv; f1 <= cf & cv; l1 <= cl & cv;
                xv <= sbyte(xrd, sel1) + $signed(xo);
                v2 <= v1; f2 <= f1; l2 <= l1;
                v3 <= v2; f3 <= f2; l3 <= l2;
            end
            always @(posedge clk or negedge rst_n)
                if (!rst_n) d4 <= 1'b0; else d4 <= l3;
            assign row_done[gr] = d4;

            // ---- 8 MACs ----
            for (gc = 0; gc < C; gc = gc + 1) begin : g_mac
                wire signed [31:0] p;
                npu_mac u_mac (.clk(clk), .a(xv), .b(wreg[9*gc +: 9]),
                               .ce(v3), .load(f3), .p(p));
                assign rowvec[gr][32*gc +: 32] = p;
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // capture finished rows (row_done is one-hot) -> drain FIFO
    // two-level AND-OR: 5 groups of 5 rows, then 5 -> 1
    // ------------------------------------------------------------------
    reg [32*C-1:0] cap1 [0:4];
    reg [4:0]      cap1_v;
    reg [32*C-1:0] cap2;
    reg            cap2_v;
    generate
        for (gr = 0; gr < 5; gr = gr + 1) begin : g_cap
            wire [32*C-1:0] part =
                ({32*C{row_done[5*gr+0]}} & rowvec[5*gr+0]) |
                ({32*C{row_done[5*gr+1]}} & rowvec[5*gr+1]) |
                ({32*C{row_done[5*gr+2]}} & rowvec[5*gr+2]) |
                ({32*C{row_done[5*gr+3]}} & rowvec[5*gr+3]) |
                ({32*C{row_done[5*gr+4]}} & rowvec[5*gr+4]);
            always @(posedge clk) cap1[gr] <= part;
            always @(posedge clk or negedge rst_n)
                if (!rst_n) cap1_v[gr] <= 1'b0;
                else        cap1_v[gr] <= |row_done[5*gr +: 5];
        end
    endgenerate
    always @(posedge clk) cap2 <= cap1[0] | cap1[1] | cap1[2] | cap1[3] | cap1[4];
    always @(posedge clk or negedge rst_n)
        if (!rst_n) cap2_v <= 1'b0; else cap2_v <= |cap1_v;

    (* ram_style = "distributed" *) reg [255:0] dfifo [0:FD-1];
    reg [6:0] df_wp, df_rp;
    always @(posedge clk) if (cap2_v) dfifo[df_wp[5:0]] <= cap2;
    wire       df_empty = (df_wp == df_rp);
    wire [255:0] df_head = dfifo[df_rp[5:0]];

    // ------------------------------------------------------------------
    // drain: pop rows, requantize, emit segments
    // ------------------------------------------------------------------
    reg [ 9:0] dg;
    reg [ 2:0] dp;
    reg [ 4:0] dr;
    reg [ 6:0] dt;          // token = 25*dp + dr
    reg [31:0] d_gaddr;     // y + 8*dg
    reg [31:0] d_rowaddr;   // y + dt*ys + 8*dg
    reg [255:0] hold;
    reg [31:0] hold_addr;
    reg [ 3:0] hold_nb;
    reg [ 9:0] hold_g;
    reg        rq_busy;
    reg [ 1:0] rq_j;
    reg [ 3:0] inflight;    // kept rows popped, segment not yet pushed

    wire d_keep   = (dt < M);
    wire can_take = !rq_busy || (rq_j == 2'd3);
    wire do_pop   = busy && !df_empty && can_take && ({1'b0, inflight} < {1'b0, seg_space});
    wire seg_push;

    always @(*) pop_row = do_pop;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            df_wp <= 0; df_rp <= 0;
            dg <= 0; dp <= 0; dr <= 0; dt <= 0; d_gaddr <= 0; d_rowaddr <= 0;
            hold <= 0; hold_addr <= 0; hold_nb <= 0; hold_g <= 0;
            rq_busy <= 1'b0; rq_j <= 0; inflight <= 0;
        end else begin
            if (cap2_v) df_wp <= df_wp + 7'd1;
            inflight <= inflight + ((do_pop && d_keep) ? 4'd1 : 4'd0) - (seg_valid ? 4'd1 : 4'd0);
            if (start) begin
                df_wp <= 0; df_rp <= 0;
                dg <= 0; dp <= 0; dr <= 0; dt <= 0;
                d_gaddr <= cfg_y_addr; d_rowaddr <= cfg_y_addr;
                rq_busy <= 1'b0; rq_j <= 0;
            end else begin
                if (rq_busy) begin
                    rq_j <= rq_j + 2'd1;
                    if (rq_j == 2'd3) rq_busy <= 1'b0;
                end
                if (do_pop) begin
                    df_rp <= df_rp + 7'd1;
                    hold      <= df_head;
                    hold_addr <= d_rowaddr;
                    hold_nb   <= (dg == NG - 10'd1) ? last_nc : 4'd8;
                    hold_g    <= dg;
                    if (d_keep) begin
                        rq_busy <= 1'b1;
                        rq_j    <= 2'd0;
                    end
                    // advance (g, p, r)
                    if (dr == R - 1) begin
                        dr <= 0;
                        if (dp == NP - 3'd1) begin
                            dp <= 0; dt <= 0;
                            dg <= dg + 10'd1;
                            d_gaddr   <= d_gaddr + 32'd8;
                            d_rowaddr <= d_gaddr + 32'd8;
                        end else begin
                            dp <= dp + 3'd1;
                            dt <= dt + 7'd1;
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

    // feed stage: bias read issued now, data next cycle
    reg        f_valid;
    reg [ 1:0] f_j;
    reg [31:0] f_acc0, f_acc1;
    reg        mq_push;
    reg [31:0] mq_push_addr;
    reg [ 3:0] mq_push_nb;
    always @(posedge clk) begin
        f_valid <= rq_busy;
        f_j     <= rq_j;
        f_acc0  <= hold[64*rq_j      +: 32];
        f_acc1  <= hold[64*rq_j + 32 +: 32];
        mq_push      <= rq_busy && (rq_j == 2'd3);
        mq_push_addr <= hold_addr;
        mq_push_nb   <= hold_nb;
    end
    always @(*) bb_ra = {hold_g[8:0], rq_j};   // n/2 = 4*g + j

    wire [31:0] bias0 = has_bias ? bb_rd0 : 32'd0;
    wire [31:0] bias1 = has_bias ? bb_rd1 : 32'd0;

    wire       q0_v, q1_v;
    wire [7:0] q0, q1;
    wire [1:0] q0_j, q1_j;
    npu_requant #(.TAGW(2)) u_rq0 (
        .clk(clk), .in_valid(f_valid), .in_acc(f_acc0), .in_bias(bias0), .in_tag(f_j),
        .mult(cfg_mult), .lshift(ls), .rshift(rs), .zp(cfg_zp),
        .act_min(cfg_act_min), .act_max(cfg_act_max),
        .out_valid(q0_v), .out_q(q0), .out_tag(q0_j));
    npu_requant #(.TAGW(2)) u_rq1 (
        .clk(clk), .in_valid(f_valid), .in_acc(f_acc1), .in_bias(bias1), .in_tag(f_j),
        .mult(cfg_mult), .lshift(ls), .rshift(rs), .zp(cfg_zp),
        .act_min(cfg_act_min), .act_max(cfg_act_max),
        .out_valid(q1_v), .out_q(q1), .out_tag(q1_j));

    // segment metadata queue (rows inside the requant pipeline)
    reg [31:0] mq_addr [0:7];
    reg [ 3:0] mq_nb   [0:7];
    reg [ 2:0] mq_wp, mq_rp;
    reg [47:0] col;
    assign seg_push = q0_v && (q0_j == 2'd3);
    always @(posedge clk) begin
        if (mq_push) begin
            mq_addr[mq_wp] <= mq_push_addr;
            mq_nb[mq_wp]   <= mq_push_nb;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mq_wp <= 0; mq_rp <= 0; col <= 0;
            seg_valid <= 1'b0; seg_addr <= 0; seg_nbytes <= 0; seg_data <= 0;
        end else begin
            seg_valid <= 1'b0;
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
                seg_valid  <= 1'b1;
                seg_addr   <= mq_addr[mq_rp];
                seg_nbytes <= mq_nb[mq_rp];
                seg_data   <= {q1, q0, col};
                mq_rp <= mq_rp + 3'd1;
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
            has_bias <= 0; wtrans <= 0; M <= 0; K <= 0; N <= 0; KW <= 0; NG <= 0;
            NWT <= 0; NP <= 0; last_nc <= 0; ls <= 0; rs <= 0; xo <= 0; wo <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy     <= 1'b1;
                fin_cnt  <= 0;
                has_bias <= cfg_flags[0];
                wtrans   <= cfg_flags[1];
                M  <= m_in;
                K  <= cfg_k[11:0];
                N  <= n_in;
                KW <= (cfg_k[11:0] + 12'd3) >> 2;
                NG <= (n_in + 13'd7) >> 3;
                NWT <= (n_in + 13'd3) >> 2;
                NP <= (m_in > 7'd100) ? 3'd5 : (m_in > 7'd75) ? 3'd4 :
                      (m_in > 7'd50)  ? 3'd3 : (m_in > 7'd25) ? 3'd2 : 3'd1;
                last_nc <= {1'b0, n_in[2:0] - 3'd1} + 4'd1;
                ls <= $signed(cfg_shift) > 0 ? cfg_shift[5:0] : 6'd0;
                rs <= $signed(cfg_shift) > 0 ? 6'd0 : (6'd0 - cfg_shift[5:0]);
                xo <= cfg_x_off[8:0];
                wo <= cfg_w_off[8:0];
            end else if (busy) begin
                // finished: every tile issued, every row drained and written
                if (sq_fin && !c_valid && credits == FD && df_empty && !rq_busy &&
                    !f_valid && inflight == 0 && !seg_valid && wr_idle && rd_idle &&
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

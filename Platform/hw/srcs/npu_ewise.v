`timescale 1ns / 1ps
// =============================================================================
// npu_ewise.v -- int8 elementwise engine (ADD / SUB / MUL / SQUARED_DIFFERENCE)
//
// Output is [rows][cols]; Y[r*ys + c] for r < M, c < N (N <= 2048).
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
                                     // [6] row sums [7] no Y
    input      [31:0] cfg_btab_addr,
    input      [31:0] cfg_sum_addr,
    input      [31:0] cfg_m,
    input      [31:0] cfg_n,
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
    // TAG_T is also ROWOP's tag; each engine only takes read data while busy
    localparam TAG_L = 3'd4, TAG_A = 3'd5, TAG_B = 3'd6, TAG_T = 3'd7;

    reg        busy;
    reg        bca, bcb, keep_lut, btab;
    reg        rsum, noy;  // row sums, no Y
    reg        a_once, b_once;  // stride-0 input: one row, loaded once
    reg [ 1:0] mode;
    reg [11:0] M;          // rows (up to 4095)
    reg [11:0] N;          // cols (1..2048)
    reg [ 9:0] NW;         // words per full row = ceil(N/4)
    reg [ 5:0] ls, rs;

    // ------------------------------------------------------------------
    // request generator
    // ------------------------------------------------------------------
    // B row table: loaded (tag T) before the first row request
    (* ram_style = "distributed" *) reg [31:0] btab_ram [0:255];
    reg  [7:0] lt_i;
    reg        tab_ready;
    wire       tab_we = rd_valid && rd_tag == TAG_T && busy;
    always @(posedge clk) if (tab_we) btab_ram[lt_i] <= rd_data;

    localparam RQ_IDLE = 3'd0, RQ_LUT = 3'd1, RQ_ROWS = 3'd2, RQ_DONE = 3'd3,
               RQ_TAB = 3'd4, RQ_TABW = 3'd5;
    reg [ 2:0] rqs;
    reg [11:0] rq_row;
    reg        rq_half;      // 0: A request next, 1: B request next
    reg [31:0] rq_pa, rq_pb;
    reg [11:0] rows_done;    // rows fully consumed by the compute stage
    wire       rq_fire = rq_valid && rq_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rqs <= RQ_IDLE; rq_valid <= 1'b0; rq_addr <= 0; rq_len <= 0; rq_tag <= 0;
            rq_row <= 0; rq_half <= 0; rq_pa <= 0; rq_pb <= 0;
        end else begin
            if (rq_fire) rq_valid <= 1'b0;
            if (start) begin
                rq_row <= 0; rq_half <= 0;
                rq_pa <= cfg_a_addr; rq_pb <= cfg_b_addr;
                if (!cfg_flags[4]) begin
                    rqs <= RQ_LUT;
                    rq_valid <= 1'b1; rq_addr <= cfg_lut_addr; rq_len <= 20'd2048; rq_tag <= TAG_L;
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
                            rq_len <= {6'd0, M, 2'b00}; rq_tag <= TAG_T;
                            rqs <= RQ_TABW;
                        end
                    end
                    RQ_TABW: if (tab_ready) rqs <= RQ_ROWS;
                    RQ_ROWS: if (!rq_valid || rq_fire) begin
                        if (rq_row == M) begin
                            rqs <= RQ_DONE;
                        end else if (rq_row < rows_done + 12'd2) begin
                            if (!rq_half) begin
                                // a stride-0 A row is only requested for row 0
                                rq_valid <= !(a_once && rq_row != 12'd0);
                                rq_addr <= rq_pa;
                                rq_len  <= bca ? 20'd1 : {8'd0, N};
                                rq_tag  <= TAG_A;
                                rq_pa   <= rq_pa + cfg_a_stride;
                                rq_half <= 1'b1;
                            end else begin
                                rq_valid <= !(b_once && rq_row != 12'd0);
                                rq_addr <= btab ? btab_ram[rq_row[7:0]] : rq_pb;
                                rq_len  <= bcb ? 20'd1 : {8'd0, N};
                                rq_tag  <= TAG_B;
                                rq_pb   <= rq_pb + cfg_b_stride;
                                rq_half <= 1'b0;
                                rq_row  <= rq_row + 12'd1;
                            end
                        end
                    end
                    RQ_DONE: if (!busy) rqs <= RQ_IDLE;
                    default: ;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------
    // loader
    // ------------------------------------------------------------------
    reg [ 8:0] ll_i;             // LUT word
    reg [ 9:0] la_i, lb_i;       // word in row
    reg [11:0] la_row, lb_row;   // rows loaded
    reg        lut_ready;
    wire [9:0] na = bca ? 10'd1 : NW;
    wire [9:0] nb = bcb ? 10'd1 : NW;

    // LUT writes go through one register stage (the read data bus fans out
    // to the 4 LUT RAMs, one per lane, below). Reads start at
    // least 3 cycles after lut_ready_d, so the delayed last write is always in
    // place.
    reg        lw_v;
    reg [ 8:0] lw_a;
    reg [31:0] lw_d;
    always @(posedge clk) begin
        lw_v <= rd_valid && rd_tag == TAG_L;
        lw_a <= ll_i;
        lw_d <= rd_data;
    end

    // row buffers: 2 slots x 512 words
    reg        bufa_we, bufb_we;
    reg [ 9:0] bufa_wa, bufb_wa;
    reg [31:0] buf_wd;
    wire [31:0] bufa_rd, bufb_rd;
    reg  [ 9:0] buf_ra_a, buf_ra_b;
    npu_sdp_ram #(.DEPTH(1024), .AW(10)) u_bufa (
        .clk(clk), .we({4{bufa_we}}), .waddr(bufa_wa), .wdata(buf_wd), .raddr(buf_ra_a), .rdata(bufa_rd));
    npu_sdp_ram #(.DEPTH(1024), .AW(10)) u_bufb (
        .clk(clk), .we({4{bufb_we}}), .waddr(bufb_wa), .wdata(buf_wd), .raddr(buf_ra_b), .rdata(bufb_rd));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ll_i <= 0; la_i <= 0; lb_i <= 0; la_row <= 0; lb_row <= 0; lut_ready <= 1'b0;
            bufa_we <= 0; bufb_we <= 0; bufa_wa <= 0; bufb_wa <= 0; buf_wd <= 0;
            lt_i <= 0; tab_ready <= 1'b0;
        end else begin
            bufa_we <= 1'b0; bufb_we <= 1'b0;
            if (start) begin
                ll_i <= 0; la_i <= 0; lb_i <= 0; la_row <= 0; lb_row <= 0;
                lut_ready <= cfg_flags[4];
                lt_i <= 0; tab_ready <= 1'b0;
            end else if (rd_valid) begin
                if (tab_we) begin
                    lt_i <= lt_i + 8'd1;
                    if ({4'd0, lt_i} == M - 12'd1) tab_ready <= 1'b1;
                end
                buf_wd <= rd_data;
                case (rd_tag)
                    TAG_L: begin
                        ll_i <= ll_i + 9'd1;
                        if (ll_i == 9'd511) lut_ready <= 1'b1;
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

    // the loader's buffer write lands one cycle after its row counter moves,
    // so compare against delayed copies to avoid reading a word being written
    reg [11:0] la_row_d, lb_row_d;
    reg        lut_ready_d;
    always @(posedge clk) begin
        la_row_d <= start ? 12'd0 : la_row;
        lb_row_d <= start ? 12'd0 : lb_row;
        lut_ready_d <= start ? 1'b0 : lut_ready;
    end
    wire a_ok = a_once ? (la_row_d != 12'd0) : (la_row_d > cs_row);
    wire b_ok = b_once ? (lb_row_d != 12'd0) : (lb_row_d > cs_row);
    wire row_ready  = a_ok && b_ok && lut_ready_d;
    wire seg_start  = (cs_e[2:0] == 3'd0);
    wire [11:0] left = N - cs_e;              // elements left in the row (>= 1)
    wire last_quad  = (left <= 12'd4);
    wire seg_end    = cs_e[2] || last_quad;
    // Writer room: a data segment is counted when it starts, a row sum when
    // the row's last quad issues. With row sums, keep room for both.
    wire wr_room    = rsum ? ({1'b0, seg_inflight} + 5'd2 <= {1'b0, seg_space})
                           : ({1'b0, seg_inflight} < {1'b0, seg_space});
    wire can_issue  = busy && !cs_fin && row_ready &&
                      (!(seg_start || (rsum && last_quad)) || wr_room);
    wire data_seg_issue = can_issue && seg_start && !noy;
    wire sum_seg_issue  = can_issue && last_quad && rsum;

    // stage 1 metadata (aligned with RAM output); pos = which half of the
    // segment, cnt = valid elements (1..4), rl = last quad of a row
    reg        s1_v, s1_end, s1_pos, s1_rl;
    reg [ 2:0] s1_cnt;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cs_fin <= 1'b0; cs_row <= 0; cs_e <= 0; cs_rowaddr <= 0; rows_done <= 0;
            s1_v <= 1'b0;
        end else begin
            s1_v <= 1'b0;
            if (start) begin
                cs_fin <= (cfg_m[11:0] == 12'd0); cs_row <= 0; cs_e <= 0; rows_done <= 0;
                cs_rowaddr <= cfg_y_addr;
            end else if (can_issue) begin
                s1_v   <= 1'b1;
                s1_cnt <= last_quad ? left[2:0] : 3'd4;
                s1_end <= seg_end;
                s1_pos <= cs_e[2];
                s1_rl  <= last_quad;
                if (last_quad) begin
                    cs_e <= 0;
                    cs_row <= cs_row + 12'd1;
                    rows_done <= rows_done + 12'd1;
                    cs_rowaddr <= cs_rowaddr + cfg_y_stride;
                    if (cs_row == M - 12'd1) cs_fin <= 1'b1;
                end else begin
                    cs_e <= cs_e + 12'd4;
                end
            end
        end
    end
    always @(*) begin
        buf_ra_a = {a_once ? 1'b0 : cs_row[0], bca ? 9'd0 : cs_e[10:2]};
        buf_ra_b = {b_once ? 1'b0 : cs_row[0], bcb ? 9'd0 : cs_e[10:2]};
    end

    // segment metadata queue: pushed at segment start
    reg [31:0] mq_addr [0:7];
    reg [ 2:0] mq_wp, mq_rp;
    always @(posedge clk) if (data_seg_issue) mq_addr[mq_wp] <= cs_rowaddr + {20'd0, cs_e};

    // control of stages 2..7 (stage 2: bytes, 3: LUT values, 4..7: arithmetic;
    // index 0 of the p* registers = stage 4)
    reg        s2_v, s2_end, s2_pos, s2_rl, s3_v, s3_end, s3_pos, s3_rl;
    reg [ 2:0] s2_cnt, s3_cnt;
    reg [ 3:0] pv, pend, ppos, prl;
    reg [ 2:0] pcnt [0:3];
    integer k;
    always @(posedge clk) begin
        s2_v <= s1_v; s2_end <= s1_end; s2_pos <= s1_pos; s2_cnt <= s1_cnt; s2_rl <= s1_rl;
        s3_v <= s2_v; s3_end <= s2_end; s3_pos <= s2_pos; s3_cnt <= s2_cnt; s3_rl <= s2_rl;
        pv[0] <= s3_v; pend[0] <= s3_end; ppos[0] <= s3_pos; pcnt[0] <= s3_cnt; prl[0] <= s3_rl;
        for (k = 1; k < 4; k = k + 1) begin
            pv[k] <= pv[k-1]; pend[k] <= pend[k-1]; ppos[k] <= ppos[k-1]; pcnt[k] <= pcnt[k-1];
            prl[k] <= prl[k-1];
        end
    end

    // four lanes: lane j takes byte j of the word (byte 0 when broadcast).
    // Each lane has its own copy of LA and LB in one dual-port block RAM
    // (words 0..255 = LA, 256..511 = LB): port A takes the LUT writes and
    // reads LA, port B reads LB. Writes never overlap compute reads.
    wire [31:0] q_word;        // requantized outputs, lane j in byte j
    wire [ 3:0] q_vs;          // all lanes agree; lane 0 is used
    wire [23:0] q_tags;        // {cnt, rl, end, pos} per lane; lane 0 is used
    genvar j;
    generate for (j = 0; j < 4; j = j + 1) begin : g_lane
        (* ram_style = "block" *) reg [31:0] lut [0:511];

        reg        [ 7:0] s2_a, s2_b;
        reg        [31:0] s3_A, s3_B;
        reg        [31:0] s4_sum, s5_sum, s6_sum, s7_v;
        reg        [17:0] s4_pa, s4_pb;
        reg signed [17:0] s5_ma, s5_mb;
        reg signed [35:0] s6_p;
        always @(posedge clk) begin
            s2_a <= bca ? bufa_rd[7:0] : bufa_rd[8*j +: 8];
            s2_b <= bcb ? bufb_rd[7:0] : bufb_rd[8*j +: 8];
        end
        wire [8:0] pa_addr = lw_v ? lw_a : {1'b0, s2_a};
        always @(posedge clk) begin        // port A
            if (lw_v) lut[pa_addr] <= lw_d;
            s3_A <= lut[pa_addr];
        end
        always @(posedge clk)              // port B
            s3_B <= lut[{1'b1, s2_b}];
        always @(posedge clk) begin
            s4_sum <= s3_A + s3_B;
            s4_pa  <= s3_A[17:0];
            s4_pb  <= s3_B[17:0];

            s5_ma  <= (mode == 2'd1) ? s4_pa : s4_sum[17:0];
            s5_mb  <= (mode == 2'd1) ? s4_pb : s4_sum[17:0];
            s5_sum <= s4_sum;

            s6_p   <= s5_ma * s5_mb;
            s6_sum <= s5_sum;

            s7_v   <= (mode == 2'd0) ? s6_sum : s6_p[31:0];
        end

        npu_requant #(.TAGW(6)) u_q (
            .clk(clk), .in_valid(pv[3]), .in_acc(s7_v), .in_bias(32'd0),
            .in_tag({pcnt[3], prl[3], pend[3], ppos[3]}),
            .mult(cfg_mult), .lshift(ls), .rshift(rs), .zp(cfg_zp),
            .act_min(cfg_act_min), .act_max(cfg_act_max),
            .out_valid(q_vs[j]), .out_q(q_word[8*j +: 8]), .out_tag(q_tags[6*j +: 6]));
    end endgenerate
    wire       q_v   = q_vs[0];
    wire [5:0] q_tag = q_tags[5:0];

    // collector: two issues fill one 8-byte segment. Bytes past cnt are left
    // over from earlier words; seg_nbytes keeps them from being written.
    wire [2:0]  q_cnt = q_tag[5:3];
    wire        q_rl  = q_tag[2];
    wire        q_end = q_tag[1];
    wire        q_pos = q_tag[0];
    reg  [63:0] col;
    wire [63:0] col_next = q_pos ? {q_word, col[31:0]} : {col[63:32], q_word};

    // row sums: the valid bytes of each word (stage A), then the running sum
    // of the row (stage B). |sum| <= 128 * 2048, so 20 bits are enough.
    wire signed [7:0] qb0 = q_word[7:0],   qb1 = q_word[15:8];
    wire signed [7:0] qb2 = q_word[23:16], qb3 = q_word[31:24];
    reg               qa_v, qa_rl;
    reg  signed [9:0] qa_sum;
    reg  signed [19:0] row_acc;
    wire signed [19:0] row_total = row_acc + qa_sum;
    reg                sum_pend;   // a finished row sum waits for the writer port
    reg  signed [19:0] sum_val;
    reg  [31:0]        sum_ptr;
    always @(posedge clk) begin
        qa_v   <= q_v;
        qa_rl  <= q_v && q_rl;
        qa_sum <= qb0 + (q_cnt > 3'd1 ? qb1 : 8'sd0) + (q_cnt > 3'd2 ? qb2 : 8'sd0) +
                  (q_cnt > 3'd3 ? qb3 : 8'sd0);
    end

    // Data segments have the port first (their bytes are only valid in this
    // cycle); a pending row sum goes out in the next free cycle. With N >= 5
    // a row has fewer data segments than cycles, so a sum always leaves
    // before the next row's sum is ready.
    wire data_emit = q_v && q_end && !noy;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col <= 0; mq_wp <= 0; mq_rp <= 0; seg_inflight <= 0; sum_ptr <= 0;
            seg_valid <= 1'b0; seg_addr <= 0; seg_nbytes <= 0; seg_data <= 0;
            row_acc <= 0; sum_pend <= 1'b0; sum_val <= 0;
        end else begin
            seg_valid <= 1'b0;
            seg_inflight <= seg_inflight + (data_seg_issue ? 4'd1 : 4'd0)
                                         + (sum_seg_issue ? 4'd1 : 4'd0)
                                         - (seg_valid ? 4'd1 : 4'd0);
            if (data_seg_issue) mq_wp <= mq_wp + 3'd1;
            if (q_v) col <= col_next;
            if (data_emit) begin
                seg_valid  <= 1'b1;
                seg_addr   <= mq_addr[mq_rp];
                seg_nbytes <= {1'b0, q_pos, 2'b00} + {1'b0, q_cnt};
                seg_data   <= col_next;
                mq_rp <= mq_rp + 3'd1;
            end else if (sum_pend) begin
                seg_valid  <= 1'b1;
                seg_addr   <= sum_ptr;
                seg_nbytes <= 4'd4;
                seg_data   <= {32'd0, {12{sum_val[19]}}, sum_val};
                sum_ptr    <= sum_ptr + 32'd4;
                sum_pend   <= 1'b0;
            end
            if (qa_v) begin
                row_acc <= qa_rl ? 20'sd0 : row_total;
                if (qa_rl && rsum) begin sum_pend <= 1'b1; sum_val <= row_total; end
            end
            if (start) begin
                mq_wp <= 0; mq_rp <= 0; sum_ptr <= cfg_sum_addr;
                row_acc <= 0; sum_pend <= 1'b0;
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
            bca <= 0; bcb <= 0; keep_lut <= 0; btab <= 0; mode <= 0; M <= 0; N <= 0; NW <= 0; ls <= 0; rs <= 0;
            rsum <= 0; noy <= 0; a_once <= 0; b_once <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy <= 1'b1; fin_cnt <= 0;
                bca <= cfg_flags[0]; bcb <= cfg_flags[1]; mode <= cfg_flags[3:2];
                keep_lut <= cfg_flags[4]; btab <= cfg_flags[5];
                rsum <= cfg_flags[6]; noy <= cfg_flags[7];
                a_once <= (cfg_a_stride == 32'd0);
                b_once <= (cfg_b_stride == 32'd0) && !cfg_flags[5];
                M <= cfg_m[11:0]; N <= cfg_n[11:0];
                NW <= (cfg_n[11:0] + 12'd3) >> 2;
                ls <= $signed(cfg_shift) > 0 ? cfg_shift[5:0] : 6'd0;
                rs <= $signed(cfg_shift) > 0 ? 6'd0 : (6'd0 - cfg_shift[5:0]);
            end else if (busy) begin
                if (cs_fin && seg_inflight == 0 && !seg_valid && wr_idle && rd_idle &&
                    rqs == RQ_DONE && !rq_valid) begin
                    fin_cnt <= fin_cnt + 4'd1;
                    if (fin_cnt == 4'd3) begin busy <= 1'b0; done <= 1'b1; end
                end else fin_cnt <= 0;
            end
        end
    end
endmodule

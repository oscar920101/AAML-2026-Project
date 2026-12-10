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
// Throughput: 2 elements / cycle when the memory keeps up.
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
    input      [31:0] cfg_btab_addr,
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
                            rq_valid <= 1'b1;
                            if (!rq_half) begin
                                rq_addr <= rq_pa;
                                rq_len  <= bca ? 20'd1 : {8'd0, N};
                                rq_tag  <= TAG_A;
                                rq_pa   <= rq_pa + cfg_a_stride;
                                rq_half <= 1'b1;
                            end else begin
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

    // LUT copies: [lane][table]
    (* ram_style = "distributed" *) reg [31:0] lut_a0 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_a1 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_b0 [0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_b1 [0:255];
    // LUT writes go through one register stage (the read data bus fans out
    // to 4 RAM copies across the die). Reads start at least 3 cycles after
    // lut_ready_d, so the delayed last write is always in place.
    reg        lw_v;
    reg [ 8:0] lw_a;
    reg [31:0] lw_d;
    always @(posedge clk) begin
        lw_v <= rd_valid && rd_tag == TAG_L;
        lw_a <= ll_i;
        lw_d <= rd_data;
        if (lw_v) begin
            if (!lw_a[8]) begin lut_a0[lw_a[7:0]] <= lw_d; lut_a1[lw_a[7:0]] <= lw_d; end
            else          begin lut_b0[lw_a[7:0]] <= lw_d; lut_b1[lw_a[7:0]] <= lw_d; end
        end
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
    // compute issue: one pair of elements per cycle
    // ------------------------------------------------------------------
    reg        cs_fin;
    reg [11:0] cs_row;
    reg [11:0] cs_e;           // element index (even)
    reg [31:0] cs_rowaddr;     // y + row*ys
    reg [ 3:0] seg_inflight;   // segments started, not yet handed to the writer
    wire       seg_out;        // a segment leaves the pipeline (registered push)

    // the loader's buffer write lands one cycle after its row counter moves,
    // so compare against delayed copies to avoid reading a word being written
    reg [11:0] la_row_d, lb_row_d;
    reg        lut_ready_d;
    always @(posedge clk) begin
        la_row_d <= start ? 12'd0 : la_row;
        lb_row_d <= start ? 12'd0 : lb_row;
        lut_ready_d <= start ? 1'b0 : lut_ready;
    end
    wire row_ready  = (la_row_d > cs_row) && (lb_row_d > cs_row) && lut_ready_d;
    wire seg_start  = (cs_e[2:0] == 3'd0);
    wire can_issue  = busy && !cs_fin && row_ready &&
                      (!seg_start || ({1'b0, seg_inflight} < {1'b0, seg_space}));
    wire last_pair  = (cs_e + 12'd2 >= N);
    wire seg_end    = (cs_e[2:0] == 3'd6) || last_pair;

    // stage 1 metadata (aligned with RAM output)
    reg        s1_v, s1_v2, s1_end;
    reg [ 1:0] s1_sa0, s1_sa1, s1_sb0, s1_sb1;
    reg [ 2:0] s1_pos;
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
                s1_v2  <= (cs_e + 12'd1 < N);
                s1_end <= seg_end;
                s1_pos <= cs_e[2:0];
                s1_sa0 <= bca ? 2'd0 : cs_e[1:0];
                s1_sa1 <= bca ? 2'd0 : cs_e[1:0] + 2'd1;
                s1_sb0 <= bcb ? 2'd0 : cs_e[1:0];
                s1_sb1 <= bcb ? 2'd0 : cs_e[1:0] + 2'd1;
                if (last_pair) begin
                    cs_e <= 0;
                    cs_row <= cs_row + 12'd1;
                    rows_done <= rows_done + 12'd1;
                    cs_rowaddr <= cs_rowaddr + cfg_y_stride;
                    if (cs_row == M - 12'd1) cs_fin <= 1'b1;
                end else begin
                    cs_e <= cs_e + 12'd2;
                end
            end
        end
    end
    always @(*) begin
        buf_ra_a = {cs_row[0], bca ? 9'd0 : cs_e[10:2]};
        buf_ra_b = {cs_row[0], bcb ? 9'd0 : cs_e[10:2]};
    end

    // segment metadata queue: pushed at segment start
    reg [31:0] mq_addr [0:7];
    reg [ 2:0] mq_wp, mq_rp;
    always @(posedge clk) if (can_issue && seg_start) mq_addr[mq_wp] <= cs_rowaddr + {20'd0, cs_e};

    // stage 2: byte select -> LUT index
    function [7:0] byte_of; input [31:0] w; input [1:0] s;
        byte_of = w >> {s, 3'b000};
    endfunction
    reg        s2_v, s2_v2, s2_end;
    reg [ 2:0] s2_pos;
    reg [ 7:0] s2_a0, s2_a1, s2_b0, s2_b1;
    // stage 3: LUT values
    reg        s3_v, s3_v2, s3_end;
    reg [ 2:0] s3_pos;
    reg [31:0] s3_A0, s3_A1, s3_B0, s3_B1;
    // stage 4..7: arithmetic
    reg [31:0] s4_sum0, s4_sum1;
    reg [17:0] s4_pa0, s4_pb0, s4_pa1, s4_pb1;
    reg signed [17:0] s5_ma0, s5_mb0, s5_ma1, s5_mb1;
    reg [31:0] s5_sum0, s5_sum1, s6_sum0, s6_sum1;
    reg signed [35:0] s6_p0, s6_p1;
    reg [31:0] s7_v0, s7_v1;
    reg [ 4:0] pv, pv2, pend;          // valid / v2 / end for stages 4..8
    reg [ 2:0] ppos [0:4];
    integer k;
    always @(posedge clk) begin
        s2_v <= s1_v; s2_v2 <= s1_v2; s2_end <= s1_end; s2_pos <= s1_pos;
        s2_a0 <= byte_of(bufa_rd, s1_sa0); s2_a1 <= byte_of(bufa_rd, s1_sa1);
        s2_b0 <= byte_of(bufb_rd, s1_sb0); s2_b1 <= byte_of(bufb_rd, s1_sb1);

        s3_v <= s2_v; s3_v2 <= s2_v2; s3_end <= s2_end; s3_pos <= s2_pos;
        s3_A0 <= lut_a0[s2_a0]; s3_A1 <= lut_a1[s2_a1];
        s3_B0 <= lut_b0[s2_b0]; s3_B1 <= lut_b1[s2_b1];

        s4_sum0 <= s3_A0 + s3_B0;  s4_sum1 <= s3_A1 + s3_B1;
        s4_pa0 <= s3_A0[17:0]; s4_pb0 <= s3_B0[17:0];
        s4_pa1 <= s3_A1[17:0]; s4_pb1 <= s3_B1[17:0];

        s5_ma0 <= (mode == 2'd1) ? s4_pa0 : s4_sum0[17:0];
        s5_mb0 <= (mode == 2'd1) ? s4_pb0 : s4_sum0[17:0];
        s5_ma1 <= (mode == 2'd1) ? s4_pa1 : s4_sum1[17:0];
        s5_mb1 <= (mode == 2'd1) ? s4_pb1 : s4_sum1[17:0];
        s5_sum0 <= s4_sum0; s5_sum1 <= s4_sum1;

        s6_p0 <= s5_ma0 * s5_mb0; s6_p1 <= s5_ma1 * s5_mb1;
        s6_sum0 <= s5_sum0; s6_sum1 <= s5_sum1;

        s7_v0 <= (mode == 2'd0) ? s6_sum0 : s6_p0[31:0];
        s7_v1 <= (mode == 2'd0) ? s6_sum1 : s6_p1[31:0];

        // control through stages 4..7 (index 0 = stage 4)
        pv[0] <= s3_v; pv2[0] <= s3_v2; pend[0] <= s3_end; ppos[0] <= s3_pos;
        for (k = 1; k < 4; k = k + 1) begin
            pv[k] <= pv[k-1]; pv2[k] <= pv2[k-1]; pend[k] <= pend[k-1]; ppos[k] <= ppos[k-1];
        end
    end
    // stage 7 control = index 3

    // requant lanes: tag = {v2, end, pos[2:0]}
    wire       q0_v, q1_v;
    wire [7:0] q0, q1;
    wire [4:0] q_tag, q1_tag;
    npu_requant #(.TAGW(5)) u_q0 (
        .clk(clk), .in_valid(pv[3]), .in_acc(s7_v0), .in_bias(32'd0),
        .in_tag({pv2[3], pend[3], ppos[3]}),
        .mult(cfg_mult), .lshift(ls), .rshift(rs), .zp(cfg_zp),
        .act_min(cfg_act_min), .act_max(cfg_act_max),
        .out_valid(q0_v), .out_q(q0), .out_tag(q_tag));
    npu_requant #(.TAGW(5)) u_q1 (
        .clk(clk), .in_valid(pv[3]), .in_acc(s7_v1), .in_bias(32'd0),
        .in_tag({pv2[3], pend[3], ppos[3]}),
        .mult(cfg_mult), .lshift(ls), .rshift(rs), .zp(cfg_zp),
        .act_min(cfg_act_min), .act_max(cfg_act_max),
        .out_valid(q1_v), .out_q(q1), .out_tag(q1_tag));

    // collector
    reg [63:0] col;
    wire [2:0] q_pos = q_tag[2:0];
    wire       q_end = q_tag[3];
    wire       q_v2  = q_tag[4];
    wire [63:0] col_next = (col & ~(64'hFFFF << {q_pos, 3'b000})) |
                           ({48'd0, (q_v2 ? q1 : 8'd0), q0} << {q_pos, 3'b000});
    assign seg_out = seg_valid;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col <= 0; mq_wp <= 0; mq_rp <= 0; seg_inflight <= 0;
            seg_valid <= 1'b0; seg_addr <= 0; seg_nbytes <= 0; seg_data <= 0;
        end else begin
            seg_valid <= 1'b0;
            seg_inflight <= seg_inflight + ((can_issue && seg_start) ? 4'd1 : 4'd0)
                                         - (seg_valid ? 4'd1 : 4'd0);
            if (can_issue && seg_start) mq_wp <= mq_wp + 3'd1;
            if (start) begin mq_wp <= 0; mq_rp <= 0; end
            if (q0_v) begin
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
            bca <= 0; bcb <= 0; keep_lut <= 0; btab <= 0; mode <= 0; M <= 0; N <= 0; NW <= 0; ls <= 0; rs <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy <= 1'b1; fin_cnt <= 0;
                bca <= cfg_flags[0]; bcb <= cfg_flags[1]; mode <= cfg_flags[3:2];
                keep_lut <= cfg_flags[4]; btab <= cfg_flags[5];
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

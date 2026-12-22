`timescale 1ns / 1ps
// =============================================================================
// npu_axi_rd.v -- AXI4 read engine
//
// Accepts requests {addr, len (bytes), tag}. For each request it delivers
// ceil(len/4) words; word i = bytes [addr+4i .. addr+4i+3] (little endian),
// bytes beyond len are zero. Any byte alignment is allowed.
//   * bursts: INCR, 4 bytes/beat, <= 256 beats, never crossing 4 KB
//   * up to max_out bursts outstanding (R data returns in order, one ID) and
//     up to MD requests queued, so short bursts can hide the DDR latency
//   * back-to-back requests stream without a gap on the R side: the next
//     request's meta waits in n_* and is taken with the last beat
//   * RREADY is dropped for one cycle when an unaligned request needs a final
//     "flush" word (its last word lies entirely in the previous beat)
// =============================================================================
module npu_axi_rd (
    input             clk,
    input             rst_n,
    input      [ 4:0] max_out,     // 1..16
    // request
    input             req_valid,
    output            req_ready,
    input      [31:0] req_addr,
    input      [19:0] req_len,
    input      [ 2:0] req_tag,
    // packed output words
    output reg        out_valid,
    output reg [31:0] out_data,
    output reg [ 2:0] out_tag,
    output            idle,
    // AXI AR / R
    output reg [31:0] M_AXI_ARADDR,
    output reg [ 7:0] M_AXI_ARLEN,
    output reg        M_AXI_ARVALID,
    input             M_AXI_ARREADY,
    input      [31:0] M_AXI_RDATA,
    input             M_AXI_RLAST,
    input             M_AXI_RVALID,
    output            M_AXI_RREADY
);
    // ------------------------------------------------------------------
    // request -> meta FIFO (for the R side) + burst issue (AR side)
    // ------------------------------------------------------------------
    localparam MD = 16;  // meta FIFO depth
    // {off, tail (len mod 4), beats, words, tag}
    (* ram_style = "distributed" *) reg [42:0] m_mem [0:MD-1];
    reg  [3:0]  m_wp, m_rp;
    reg  [4:0]  m_cnt;

    reg         ar_busy;          // bursts of the current request still to issue
    reg  [31:0] ar_cur;           // next burst address (4-byte aligned)
    reg  [17:0] ar_left;          // beats still to request
    reg  [ 4:0] outstanding;      // bursts issued, RLAST not yet seen

    wire        m_full  = (m_cnt == MD);
    assign req_ready = !ar_busy && !m_full;
    wire        req_fire = req_valid && req_ready;

    wire [17:0] req_beats = ({16'd0, req_addr[1:0]} + req_len + 20'd3) >> 2;
    wire [17:0] req_words = (req_len + 20'd3) >> 2;

    // burst length for ar_cur: min(left, 256, to 4KB)
    wire [10:0] to_4k = 11'd1024 - {1'b0, ar_cur[11:2]};
    wire [17:0] lim   = (to_4k < 11'd256) ? {7'd0, to_4k} : 18'd256;
    wire        ar_end = (ar_left <= lim);           // this burst is the last one
    wire [17:0] blen  = ar_end ? ar_left : lim;
    // Only used when more bursts follow, so this burst has lim beats: up to
    // the next 4 KB page if ar_cur is in the page's last KB, else 1 KB
    // (timing, 110 MHz: no compare and full-length add in front of ar_cur).
    wire        ar_pg  = (ar_cur[11:10] == 2'b11);
    wire [31:0] ar_nx  = {ar_cur[31:12] + {19'd0, ar_pg}, ar_cur[11:10] + 2'd1,
                          ar_pg ? 10'd0 : ar_cur[9:0]};

    wire ar_fire = M_AXI_ARVALID && M_AXI_ARREADY;
    wire r_fire  = M_AXI_RVALID && M_AXI_RREADY;
    wire r_last_fire = r_fire && M_AXI_RLAST;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ar_busy <= 1'b0; ar_cur <= 0; ar_left <= 0;
            M_AXI_ARVALID <= 1'b0; M_AXI_ARADDR <= 0; M_AXI_ARLEN <= 0;
            outstanding <= 0;
            m_wp <= 0;
        end else begin
            outstanding <= outstanding + (ar_fire ? 5'd1 : 5'd0) - (r_last_fire ? 5'd1 : 5'd0);
            if (req_fire) begin
                ar_busy <= 1'b1;
                ar_cur  <= {req_addr[31:2], 2'b00};
                ar_left <= req_beats;
                m_wp <= m_wp + 4'd1;
            end
            if (M_AXI_ARVALID) begin
                if (M_AXI_ARREADY) M_AXI_ARVALID <= 1'b0;
            end else if (ar_busy && outstanding < max_out) begin
                M_AXI_ARVALID <= 1'b1;
                M_AXI_ARADDR  <= ar_cur;
                M_AXI_ARLEN   <= blen[7:0] - 8'd1;
                ar_cur  <= ar_nx;
                ar_left <= ar_left - lim;
                if (ar_end) ar_busy <= 1'b0;
            end
        end
    end

    always @(posedge clk)
        if (req_fire) m_mem[m_wp] <= {req_addr[1:0], req_len[1:0], req_beats, req_words, req_tag};

    // ------------------------------------------------------------------
    // R side: pack beats into words
    // ------------------------------------------------------------------
    reg         r_active;     // meta of the current request loaded
    reg  [1:0]  r_off;
    reg  [17:0] r_beats_left; // beats still to receive for this request
    reg  [17:0] r_words_left; // words still to emit
    reg         r_last_b;     // r_beats_left == 1
    reg  [ 2:0] r_tag;
    reg  [31:0] prev;
    reg         have_prev;
    reg         flush;        // emit the final word from prev, no beat taken

    assign M_AXI_RREADY = r_active && !flush;

    // {hi, lo} >> 8*off
    function [31:0] pack;
        input [31:0] lo, hi;
        input [1:0] o;
        reg [63:0] cat;
        begin
            cat  = {hi, lo} >> {o, 3'b000};
            pack = cat[31:0];
        end
    endfunction

    // zero bytes beyond the request length in the last word
    function [31:0] tailmask;
        input [31:0] d;
        input [1:0] t;   // number of valid bytes mod 4 (0 = all 4)
        begin
            case (t)
                2'd1: tailmask = {24'd0, d[7:0]};
                2'd2: tailmask = {16'd0, d[15:0]};
                2'd3: tailmask = {8'd0, d[23:0]};
                default: tailmask = d;
            endcase
        end
    endfunction

    reg  [1:0] r_tail;   // len mod 4 of current request
    // next request's meta, read out of the FIFO ahead of time
    reg         n_v;
    reg  [42:0] n_m;
    wire        m_empty  = (m_cnt == 0);
    // words left after this beat's word: 0 = no flush word needed
    wire        beat     = r_active && !flush && M_AXI_RVALID;
    wire        end_beat = beat && r_last_b &&
                           (r_off == 2'd0 || r_words_left == (have_prev ? 18'd1 : 18'd0));
    wire        take_n   = n_v && (!r_active || flush || end_beat);
    wire        pop_meta = !m_empty && (!n_v || take_n);
    wire [31:0] w_now = (r_off == 2'd0) ? M_AXI_RDATA : pack(prev, M_AXI_RDATA, r_off);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_rp <= 0; m_cnt <= 0;
            n_v <= 1'b0; n_m <= 0; r_last_b <= 1'b0;
            r_active <= 1'b0; r_off <= 0; r_beats_left <= 0; r_words_left <= 0;
            r_tag <= 0; r_tail <= 0; prev <= 0; have_prev <= 1'b0; flush <= 1'b0;
            out_valid <= 1'b0; out_data <= 0; out_tag <= 0;
        end else begin
            out_valid <= 1'b0;
            m_cnt <= m_cnt + (req_fire ? 5'd1 : 5'd0) - (pop_meta ? 5'd1 : 5'd0);
            if (pop_meta) begin
                n_v  <= 1'b1;
                n_m  <= m_mem[m_rp];
                m_rp <= m_rp + 4'd1;
            end else if (take_n) begin
                n_v <= 1'b0;
            end
            if (flush) begin
                // last word = remaining bytes of prev (zero padded)
                out_valid <= 1'b1;
                out_data  <= tailmask(pack(prev, 32'd0, r_off), r_tail);
                out_tag   <= r_tag;
                flush     <= 1'b0;
                r_active  <= 1'b0;
            end else if (r_active && M_AXI_RVALID) begin
                prev      <= M_AXI_RDATA;
                have_prev <= 1'b1;
                r_beats_left <= r_beats_left - 18'd1;
                r_last_b     <= (r_beats_left == 18'd2);
                if (r_off == 2'd0 || have_prev) begin
                    if (r_words_left != 0) begin
                        out_valid <= 1'b1;
                        out_data  <= (r_words_left == 18'd1) ? tailmask(w_now, r_tail) : w_now;
                        out_tag   <= r_tag;
                        r_words_left <= r_words_left - 18'd1;
                    end
                end
                // last beat of this request
                if (end_beat)      r_active <= 1'b0;
                else if (r_last_b) flush <= 1'b1;            // one more word to emit
            end
            // next request (overrides the end of the current one above)
            if (take_n) begin
                r_active     <= 1'b1;
                {r_off, r_tail, r_beats_left, r_words_left, r_tag} <= n_m;
                r_last_b     <= (n_m[38:21] == 18'd1);
                have_prev    <= 1'b0;
            end
        end
    end

    assign idle = !ar_busy && !M_AXI_ARVALID && (outstanding == 0) && m_empty && !n_v && !r_active && !flush;
endmodule

`timescale 1ns / 1ps
// =============================================================================
// npu_axi_rd.v -- AXI4 read engine
//
// Accepts requests {addr, len (bytes), tag}. For each request it delivers
// ceil(len/4) words; word i = bytes [addr+4i .. addr+4i+3] (little endian),
// bytes beyond len are zero. Any byte alignment is allowed.
//   * bursts: INCR, 4 bytes/beat, <= 256 beats, never crossing 4 KB
//   * up to MAX_OUT bursts outstanding (R data returns in order, one ID)
//   * RREADY is dropped for one cycle when an unaligned request needs a final
//     "flush" word (its last word lies entirely in the previous beat)
// =============================================================================
module npu_axi_rd #(
    parameter MAX_OUT = 4
) (
    input             clk,
    input             rst_n,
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
    localparam MD = 4;  // meta FIFO depth
    reg  [1:0]  m_off   [0:MD-1];
    reg  [17:0] m_beats [0:MD-1];
    reg  [17:0] m_words [0:MD-1];
    reg  [ 2:0] m_tag   [0:MD-1];
    reg  [1:0]  m_wp, m_rp;
    reg  [2:0]  m_cnt;

    reg         ar_busy;          // bursts of the current request still to issue
    reg  [31:0] ar_cur;           // next burst address (4-byte aligned)
    reg  [17:0] ar_left;          // beats still to request
    reg  [ 3:0] outstanding;      // bursts issued, RLAST not yet seen

    wire        m_full  = (m_cnt == MD);
    assign req_ready = !ar_busy && !m_full;
    wire        req_fire = req_valid && req_ready;

    wire [17:0] req_beats = ({16'd0, req_addr[1:0]} + req_len + 20'd3) >> 2;
    wire [17:0] req_words = (req_len + 20'd3) >> 2;

    // burst length for ar_cur: min(left, 256, to 4KB)
    wire [10:0] to_4k = 11'd1024 - {1'b0, ar_cur[11:2]};
    wire [17:0] lim   = (to_4k < 11'd256) ? {7'd0, to_4k} : 18'd256;
    wire [17:0] blen  = (ar_left < lim) ? ar_left : lim;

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
            outstanding <= outstanding + (ar_fire ? 4'd1 : 4'd0) - (r_last_fire ? 4'd1 : 4'd0);
            if (req_fire) begin
                ar_busy <= 1'b1;
                ar_cur  <= {req_addr[31:2], 2'b00};
                ar_left <= req_beats;
                m_off[m_wp]   <= req_addr[1:0];
                m_beats[m_wp] <= req_beats;
                m_words[m_wp] <= req_words;
                m_tag[m_wp]   <= req_tag;
                m_wp <= m_wp + 2'd1;
            end
            if (M_AXI_ARVALID) begin
                if (M_AXI_ARREADY) M_AXI_ARVALID <= 1'b0;
            end else if (ar_busy && (outstanding + (ar_fire ? 4'd1 : 4'd0)) < MAX_OUT) begin
                M_AXI_ARVALID <= 1'b1;
                M_AXI_ARADDR  <= ar_cur;
                M_AXI_ARLEN   <= blen[7:0] - 8'd1;
                ar_cur  <= ar_cur + {blen[15:0], 2'b00};
                ar_left <= ar_left - blen;
                if (ar_left == blen) ar_busy <= 1'b0;
            end
        end
    end

    // ------------------------------------------------------------------
    // R side: pack beats into words
    // ------------------------------------------------------------------
    reg         r_active;     // meta of the current request loaded
    reg  [1:0]  r_off;
    reg  [17:0] r_beats_left; // beats still to receive for this request
    reg  [17:0] r_words_left; // words still to emit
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
    // keep len mod 4: words*4 - len = pad; derive from beats/off is awkward,
    // so store it alongside the meta
    reg  [1:0] m_tail [0:MD-1];
    always @(posedge clk) if (req_fire) m_tail[m_wp] <= req_len[1:0];

    wire        m_empty = (m_cnt == 0);
    wire        pop_meta = !r_active && !m_empty;
    wire [31:0] w_now = (r_off == 2'd0) ? M_AXI_RDATA : pack(prev, M_AXI_RDATA, r_off);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_rp <= 0; m_cnt <= 0;
            r_active <= 1'b0; r_off <= 0; r_beats_left <= 0; r_words_left <= 0;
            r_tag <= 0; r_tail <= 0; prev <= 0; have_prev <= 1'b0; flush <= 1'b0;
            out_valid <= 1'b0; out_data <= 0; out_tag <= 0;
        end else begin
            out_valid <= 1'b0;
            m_cnt <= m_cnt + (req_fire ? 3'd1 : 3'd0) - (pop_meta ? 3'd1 : 3'd0);
            if (pop_meta) begin
                r_active     <= 1'b1;
                r_off        <= m_off[m_rp];
                r_beats_left <= m_beats[m_rp];
                r_words_left <= m_words[m_rp];
                r_tag        <= m_tag[m_rp];
                r_tail       <= m_tail[m_rp];
                have_prev    <= 1'b0;
                m_rp <= m_rp + 2'd1;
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
                if (r_off == 2'd0 || have_prev) begin
                    if (r_words_left != 0) begin
                        out_valid <= 1'b1;
                        out_data  <= (r_words_left == 18'd1) ? tailmask(w_now, r_tail) : w_now;
                        out_tag   <= r_tag;
                        r_words_left <= r_words_left - 18'd1;
                    end
                end
                if (r_beats_left == 18'd1) begin
                    // last beat of this request
                    if ((r_off != 2'd0) &&
                        ((r_words_left - ((r_off == 2'd0 || have_prev) ? 18'd1 : 18'd0)) != 0))
                        flush <= 1'b1;            // one more word to emit
                    else
                        r_active <= 1'b0;
                end
            end
        end
    end

    assign idle = !ar_busy && !M_AXI_ARVALID && (outstanding == 0) && m_empty && !r_active && !flush;
endmodule

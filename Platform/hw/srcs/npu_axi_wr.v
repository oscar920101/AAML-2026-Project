`timescale 1ns / 1ps
// =============================================================================
// npu_axi_wr.v -- AXI4 write engine for short byte segments
//
// Accepts segments {addr, nbytes (1..8), data[63:0] (byte 0 = data[7:0])}
// at any byte alignment.
//
// Line coalescing: the engines emit their output as a stream of 8-byte
// segments, and a 2-beat AXI burst per segment costs the DDR controller about
// as much as a full line. Aligned 8-byte segments that continue each other
// inside one 32-byte line are therefore merged into one burst of up to 8
// beats. Any other segment becomes its own burst of <= 3 beats with byte
// strobes (two bursts if it would cross a 4 KB boundary). The merge buffer is
// sent when its line is complete, when the next segment does not continue it,
// or after FLUSH_IDLE cycles without a segment. It holds one FIFO entry's worth
// of space, so seg_space counts it as used and the producers' flow control is
// unchanged: a segment never adds more than one FIFO entry.
//
// Multi-line bursts: whole lines that follow each other go out as one burst of
// up to 16 lines (128 beats; burst_sel: 8 or 4), which ends at a 512-byte
// (256, 128) boundary, so it never crosses a 4 KB page. Every switch between a
// read stream and a write costs the DDR controller a bus turnaround. A run of lines is closed by a full
// group, by an entry that does not continue it, or after RUN_IDLE cycles
// without a further line.
//
// AW and W run decoupled (W never gets ahead of AW); B responses are counted
// and 'idle' is only high once every burst has been acknowledged.
//
// Hardware coherence: before an entry's AW is issued, every 32-byte line it
// touches is invalidated in the CPU's D-cache (coh_req / coh_line, completed
// by coh_ack). A third FIFO pointer (ivp) runs ahead of the AW pointer so the
// invalidations overlap with the writes. Invalidating BEFORE writing means a
// dirty CPU copy of the line is dropped and can never be written back over
// the NPU's data. Consecutive entries in one line need one request; the
// remembered line is forgotten whenever the writer goes idle.
// =============================================================================
module npu_axi_wr #(
    parameter DEPTH_LOG2 = 5,        // >= 5: a run of 16 lines and the one going out
    parameter FLUSH_IDLE = 4'd15,
    parameter RUN_IDLE = 5'd31
) (
    input             clk,
    input             rst_n,
    input             seg_valid,
    input      [31:0] seg_addr,
    input      [ 3:0] seg_nbytes,
    input      [63:0] seg_data,
    input      [ 1:0] burst_sel,   // lines per burst: 0: 16, 1: 4, 2: 8
    output     [ 3:0] seg_space,   // free entries (FIFO + merge buffer), at most 8
    output            idle,
    // D-cache line invalidation (line = byte address >> 5)
    output reg        coh_req,
    output reg [26:0] coh_line,
    input             coh_ack,
    // AXI AW / W / B
    output reg [31:0] M_AXI_AWADDR,
    output reg [ 7:0] M_AXI_AWLEN,
    output reg        M_AXI_AWVALID,
    input             M_AXI_AWREADY,
    output reg [31:0] M_AXI_WDATA,
    output reg [ 3:0] M_AXI_WSTRB,
    output reg        M_AXI_WLAST,
    output reg        M_AXI_WVALID,
    input             M_AXI_WREADY,
    input             M_AXI_BVALID,
    output            M_AXI_BREADY
);
    localparam D = 1 << DEPTH_LOG2;
    assign M_AXI_BREADY = 1'b1;

    // ------------------------------------------------------------------
    // Entry format (merge buffer and FIFO):
    //   wa  first word address        n1  beats in the first burst (1..8)
    //   nb  total beats (1..8)        w0  word of d that the first beat sends
    //   d   up to 8 data words        lt  line entry (all strobes set)
    //   s   byte strobes of a short entry (words 0..2)
    // A line entry keeps its words at their position in the line (d word k =
    // line word k), so w0 is its first word. A short entry starts at word 0.
    // ------------------------------------------------------------------

    // ---- merge buffer ----
    reg         cb_v;          // holds an entry
    reg         cb_lt;         // line entry (else a short entry)
    reg  [26:0] cb_line;       // line of a line entry
    reg  [ 1:0] cb_lo, cb_hi;  // first / last 8-byte slot written
    reg  [29:0] cb_wa;         // short entry: first word address
    reg  [ 1:0] cb_n1, cb_nb;  // short entry: beats
    reg  [11:0] cb_s;          // short entry: strobes
    reg  [255:0] cb_d;
    reg  [ 3:0] cb_age;        // cycles without an incoming segment

    // incoming segment
    wire        in_line  = (seg_nbytes == 4'd8) && (seg_addr[2:0] == 3'd0);
    wire [1:0]  in_slot  = seg_addr[4:3];
    wire        cb_done  = !cb_lt || (cb_hi == 2'd3);
    wire        append   = seg_valid && cb_v && !cb_done && in_line &&
                           (seg_addr[31:5] == cb_line) && (in_slot == cb_hi + 2'd1);
    wire        push     = cb_v && !append &&
                           (cb_done || seg_valid || cb_age == FLUSH_IDLE);

    // short-entry formatting
    wire [1:0]  in_off   = seg_addr[1:0];
    wire [3:0]  in_tot   = {2'b00, in_off} + seg_nbytes;           // 1..11
    wire [1:0]  in_nb    = (in_tot + 4'd3) >> 2;                    // 1..3
    wire [9:0]  in_wi    = seg_addr[11:2];                          // word in 4K page
    wire [10:0] in_room  = 11'd1024 - {1'b0, in_wi};                // words to page end
    wire [1:0]  in_n1    = (in_room < {9'd0, in_nb}) ? in_room[1:0] : in_nb;
    wire [95:0] in_d     = {32'd0, seg_data} << {in_off, 3'b000};
    wire [11:0] in_mask  = (12'd1 << seg_nbytes) - 12'd1;
    wire [11:0] in_s     = in_mask << in_off;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cb_v <= 1'b0; cb_lt <= 1'b0; cb_line <= 0; cb_lo <= 0; cb_hi <= 0;
            cb_wa <= 0; cb_n1 <= 0; cb_nb <= 0; cb_s <= 0; cb_age <= 0;
        end else begin
            if (seg_valid) cb_age <= 4'd0;
            else if (cb_v && cb_age != FLUSH_IDLE) cb_age <= cb_age + 4'd1;
            if (append) begin
                cb_hi <= in_slot;
            end else if (seg_valid) begin
                cb_v    <= 1'b1;
                cb_lt   <= in_line;
                cb_line <= seg_addr[31:5];
                cb_lo   <= in_slot; cb_hi <= in_slot;
                cb_wa   <= seg_addr[31:2];
                cb_n1   <= in_n1; cb_nb <= in_nb; cb_s <= in_s;
            end else if (push) begin
                cb_v <= 1'b0;
            end
        end
    end
    // data: a line entry writes its slot, a short entry words 0..2
    always @(posedge clk) begin
        if (seg_valid) begin
            if (in_line) begin
                if (!append || in_slot == 2'd0) cb_d[ 63:  0] <= seg_data;
                if (!append || in_slot == 2'd1) cb_d[127: 64] <= seg_data;
                if (!append || in_slot == 2'd2) cb_d[191:128] <= seg_data;
                if (!append || in_slot == 2'd3) cb_d[255:192] <= seg_data;
            end else begin
                cb_d[95:0] <= in_d;
            end
        end
    end

    // the merge buffer as an entry
    wire [29:0] e_wa = cb_lt ? {cb_line, cb_lo, 1'b0} : cb_wa;
    wire [2:0]  e_slots = {1'b0, cb_hi} - {1'b0, cb_lo} + 3'd1;   // 1..4
    wire [3:0]  e_nb = cb_lt ? {e_slots, 1'b0} : {2'b00, cb_nb};
    wire [3:0]  e_n1 = cb_lt ? e_nb : {2'b00, cb_n1};
    wire [2:0]  e_w0 = cb_lt ? {cb_lo, 1'b0} : 3'd0;

    // ---- entry FIFO ----
    reg [29:0]  f_wa  [0:D-1];
    reg [ 3:0]  f_n1  [0:D-1];
    reg [ 3:0]  f_nb  [0:D-1];
    reg [ 2:0]  f_w0  [0:D-1];
    reg         f_lt  [0:D-1];
    reg [11:0]  f_s   [0:D-1];
    reg [255:0] f_d   [0:D-1];
    reg [DEPTH_LOG2:0] wp, awp, rp;   // write, AW-read, W-read pointers
    reg [DEPTH_LOG2:0] ivp;           // entries before ivp have their lines invalidated

    // free entries: a segment that is not appended takes one, the last W beat
    // of an entry returns it
    reg  [DEPTH_LOG2:0] free;
    wire                many = |free[DEPTH_LOG2:3];
    wire                rpop;
    assign seg_space = {many, free[2:0] & {3{!many}}};
    always @(posedge clk or negedge rst_n)
        if (!rst_n) free <= D[DEPTH_LOG2:0];
        else        free <= free + {{DEPTH_LOG2{1'b0}}, rpop} - {{DEPTH_LOG2{1'b0}}, seg_valid && !append};

    always @(posedge clk) begin
        if (push) begin
            f_wa[wp[DEPTH_LOG2-1:0]] <= e_wa;
            f_n1[wp[DEPTH_LOG2-1:0]] <= e_n1;
            f_nb[wp[DEPTH_LOG2-1:0]] <= e_nb;
            f_w0[wp[DEPTH_LOG2-1:0]] <= e_w0;
            f_lt[wp[DEPTH_LOG2-1:0]] <= cb_lt;
            f_s [wp[DEPTH_LOG2-1:0]] <= cb_s;
            f_d [wp[DEPTH_LOG2-1:0]] <= cb_d;
        end
    end

    // ---- AW side ----
    reg        aw_second;     // next AW is the second burst of entry awp
    reg [7:0]  aw_ahead;      // entry parts of accepted AW bursts - parts started by W
    reg [4:0]  aw_parts;      // entry parts of the AW burst on the bus (1..16)
    reg [4:0]  rn;            // lines in the open run (entries before awp), 0: none
    reg [29:0] rn_wa;         // its first word address
    reg [26:0] rn_next;       // the line that continues it
    reg        rn_full;       // its last line ends a group
    reg [4:0]  rn_age;        // cycles without a further line
    reg [D-1:0] f_more;       // this entry's last beat is not the end of its burst
    reg [7:0]  b_pend;        // AW bursts accepted - B responses
    wire [3:0] gmask = (burst_sel == 2'd1) ? 4'b1100 : (burst_sel == 2'd2) ? 4'b1000 : 4'b0000;
    wire       aw_fire = M_AXI_AWVALID && M_AXI_AWREADY;
    wire       aw_has  = (awp != ivp);   // only entries whose lines are invalidated
    wire [DEPTH_LOG2-1:0] ai = awp[DEPTH_LOG2-1:0];
    wire [DEPTH_LOG2-1:0] ai_m1 = ai - 1'b1;
    wire       a_full = f_lt[ai] && f_nb[ai][3];                 // a whole line
    wire       a_cont = aw_has && a_full && !rn_full && (f_wa[ai][29:3] == rn_next);
    wire       rn_close = (rn != 0) && !a_cont &&
                          (rn_full || aw_has || rn_age == RUN_IDLE);

    // ---- invalidation side ----
    reg        inv_valid;     // inv_line has been invalidated during this busy period
    reg [26:0] inv_line;
    reg        iv_half;       // entry ivp spans two lines and its first is done
    wire       iv_has  = (ivp != wp);
    wire [DEPTH_LOG2-1:0] ii = ivp[DEPTH_LOG2-1:0];
    wire [26:0] iv_first = f_wa[ii][29:3];
    wire [29:0] iv_lastw = f_wa[ii] + {26'd0, f_nb[ii]} - 30'd1;
    wire [26:0] iv_last  = iv_lastw[29:3];

    // ---- W side ----
    reg        w_active;      // inside a burst
    reg [2:0]  w_beat;        // beat index within the entry
    reg [2:0]  w_end;         // last beat index of the current burst
    wire       w_fire  = M_AXI_WVALID && M_AXI_WREADY;
    wire [DEPTH_LOG2-1:0] ri = rp[DEPTH_LOG2-1:0];
    // start a new W burst (its AW has already been accepted)
    wire       w_start = (!M_AXI_WVALID || M_AXI_WREADY) && !w_active &&
                         (aw_ahead != 0) && (rp != wp);
    // the beat that ends entry ri
    wire [2:0] w_last  = w_active ? w_end
                                  : ((w_beat == 3'd0) ? f_n1[ri][2:0] - 3'd1 : f_nb[ri][2:0] - 3'd1);
    assign     rpop    = (!M_AXI_WVALID || M_AXI_WREADY) && (w_active || w_start) &&
                         (w_beat == w_last) && (w_last == f_nb[ri][2:0] - 3'd1);
    wire [2:0] w_word  = w_beat + f_w0[ri];

    function [3:0] strb_of; input [11:0] s; input [2:0] b;
        strb_of = (b == 3'd0) ? s[3:0] : (b == 3'd1) ? s[7:4] : s[11:8];
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wp <= 0; awp <= 0; rp <= 0; ivp <= 0;
            inv_valid <= 1'b0; inv_line <= 27'd0; iv_half <= 1'b0;
            coh_req <= 1'b0; coh_line <= 27'd0;
            aw_second <= 1'b0; aw_ahead <= 0; b_pend <= 0;
            aw_parts <= 5'd0; rn <= 5'd0; rn_wa <= 0; rn_next <= 0; rn_full <= 1'b0; rn_age <= 0;
            f_more <= 0;
            M_AXI_AWVALID <= 1'b0; M_AXI_AWADDR <= 0; M_AXI_AWLEN <= 0;
            M_AXI_WVALID <= 1'b0; M_AXI_WDATA <= 0; M_AXI_WSTRB <= 0; M_AXI_WLAST <= 1'b0;
            w_active <= 1'b0; w_beat <= 0; w_end <= 0;
        end else begin
            if (push) wp <= wp + 1'b1;

            // invalidation: one line request at a time, FIFO order
            if (coh_req) begin
                if (coh_ack) begin
                    coh_req   <= 1'b0;
                    inv_valid <= 1'b1;
                    inv_line  <= coh_line;
                end
            end else if (iv_has) begin
                if (!iv_half) begin
                    if (!inv_valid || inv_line != iv_first) begin
                        coh_req  <= 1'b1;
                        coh_line <= iv_first;
                    end else if (iv_last == iv_first) begin
                        ivp <= ivp + 1'b1;
                    end else begin
                        iv_half <= 1'b1;       // first line done, now the second
                    end
                end else begin
                    if (inv_line != iv_last) begin
                        coh_req  <= 1'b1;
                        coh_line <= iv_last;
                    end else begin
                        iv_half <= 1'b0;
                        ivp     <= ivp + 1'b1;
                    end
                end
            end else if (idle) begin
                inv_valid <= 1'b0;
            end

            // counters
            b_pend <= b_pend + (aw_fire ? 8'd1 : 8'd0) - (M_AXI_BVALID ? 8'd1 : 8'd0);
            aw_ahead <= aw_ahead + (aw_fire ? {3'd0, aw_parts} : 8'd0) - (w_start ? 8'd1 : 8'd0);

            // the run of whole lines
            if (rn == 0 || a_cont) rn_age <= 5'd0;
            else if (rn_age != RUN_IDLE) rn_age <= rn_age + 5'd1;
            if (a_cont && rn != 0) begin
                rn      <= rn + 5'd1;
                rn_next <= rn_next + 27'd1;
                rn_full <= &(rn_next[3:0] | gmask);
                f_more[ai_m1] <= 1'b1;
                f_more[ai]    <= 1'b0;
                awp     <= awp + 1'b1;
            end

            // AW
            if (M_AXI_AWVALID) begin
                if (M_AXI_AWREADY) M_AXI_AWVALID <= 1'b0;
            end else if (rn_close) begin
                M_AXI_AWVALID <= 1'b1;
                M_AXI_AWADDR  <= {rn_wa, 2'b00};
                M_AXI_AWLEN   <= {rn, 3'd0} - 8'd1;
                aw_parts      <= rn;
                rn            <= 5'd0;
            end else if (aw_has && rn == 0) begin
                f_more[ai] <= 1'b0;
                aw_parts   <= 5'd1;
                if (a_full) begin
                    rn      <= 5'd1;
                    rn_wa   <= f_wa[ai];
                    rn_next <= f_wa[ai][29:3] + 27'd1;
                    rn_full <= &(f_wa[ai][6:3] | gmask);
                    awp     <= awp + 1'b1;
                end else if (!aw_second) begin
                    M_AXI_AWVALID <= 1'b1;
                    M_AXI_AWADDR <= {f_wa[ai], 2'b00};
                    M_AXI_AWLEN  <= {4'd0, f_n1[ai]} - 8'd1;
                    if (f_n1[ai] != f_nb[ai]) aw_second <= 1'b1;
                    else awp <= awp + 1'b1;
                end else begin
                    M_AXI_AWVALID <= 1'b1;
                    M_AXI_AWADDR <= {f_wa[ai] + {26'd0, f_n1[ai]}, 2'b00};
                    M_AXI_AWLEN  <= {4'd0, f_nb[ai]} - {4'd0, f_n1[ai]} - 8'd1;
                    aw_second <= 1'b0;
                    awp <= awp + 1'b1;
                end
            end

            // W: load the output register whenever it is free or being taken
            if (!M_AXI_WVALID || M_AXI_WREADY) begin
                if (w_active || w_start) begin
                    M_AXI_WVALID <= 1'b1;
                    M_AXI_WDATA  <= f_d[ri][{w_word, 5'd0} +: 32];
                    M_AXI_WSTRB  <= f_lt[ri] ? 4'hF : strb_of(f_s[ri], w_beat);
                    M_AXI_WLAST  <= (w_beat == w_last) && !f_more[ri];
                    w_end        <= w_last;
                    if (w_beat == w_last) begin
                        w_active <= 1'b0;
                        if (rpop) begin
                            w_beat <= 3'd0;
                            rp     <= rp + 1'b1;
                        end else begin
                            w_beat <= w_beat + 3'd1;
                        end
                    end else begin
                        w_active <= 1'b1;
                        w_beat   <= w_beat + 3'd1;
                    end
                end else begin
                    M_AXI_WVALID <= 1'b0;
                end
            end
        end
    end

    assign idle = !cb_v && (wp == rp) && (wp == awp) && !aw_second && (rn == 0) && !M_AXI_AWVALID &&
                  !M_AXI_WVALID && (b_pend == 0);
endmodule

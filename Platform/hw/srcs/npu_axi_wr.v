`timescale 1ns / 1ps
// =============================================================================
// npu_axi_wr.v -- AXI4 write engine for short byte segments
//
// Accepts segments {addr, nbytes (1..8), data[63:0] (byte 0 = data[7:0])}
// at any byte alignment. Each segment becomes one INCR burst of <= 3 beats
// with byte strobes (two bursts if it would cross a 4 KB boundary).
// AW and W run decoupled (W never gets ahead of AW); B responses are counted
// and 'idle' is only high once every burst has been acknowledged.
//
// Hardware coherence: before a segment's AW is issued, every 32-byte line it
// touches is invalidated in the CPU's D-cache (coh_req / coh_line, completed
// by coh_ack). A third FIFO pointer (ivp) runs ahead of the AW pointer so the
// invalidations overlap with the writes. Invalidating BEFORE writing means a
// dirty CPU copy of the line is dropped and can never be written back over
// the NPU's data. Consecutive segments in one line need one request; the
// remembered line is forgotten whenever the writer goes idle.
// =============================================================================
module npu_axi_wr #(
    parameter DEPTH_LOG2 = 3
) (
    input             clk,
    input             rst_n,
    input             seg_valid,
    input      [31:0] seg_addr,
    input      [ 3:0] seg_nbytes,
    input      [63:0] seg_data,
    output     [DEPTH_LOG2:0] seg_space,   // free FIFO entries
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

    // ---- segment FIFO, pre-formatted into beats ----
    reg [29:0] f_wa  [0:D-1];   // first word address
    reg [ 1:0] f_n1  [0:D-1];   // beats in first burst (1..3)
    reg [ 1:0] f_nb  [0:D-1];   // total beats (1..3)
    reg [95:0] f_d   [0:D-1];
    reg [11:0] f_s   [0:D-1];
    reg [DEPTH_LOG2:0] wp, awp, rp;   // write, AW-read, W-read pointers
    reg [DEPTH_LOG2:0] ivp;           // entries before ivp have their lines invalidated

    wire [DEPTH_LOG2:0] cnt = wp - rp;
    assign seg_space = D[DEPTH_LOG2:0] - cnt;

    // formatting of the incoming segment
    wire [1:0]  in_off   = seg_addr[1:0];
    wire [3:0]  in_tot   = {2'b00, in_off} + seg_nbytes;           // 1..11
    wire [1:0]  in_nb    = (in_tot + 4'd3) >> 2;                    // 1..3
    wire [9:0]  in_wi    = seg_addr[11:2];                          // word in 4K page
    wire [10:0] in_room  = 11'd1024 - {1'b0, in_wi};                // words to page end
    wire [1:0]  in_n1    = (in_room < {9'd0, in_nb}) ? in_room[1:0] : in_nb;
    wire [95:0] in_d     = {32'd0, seg_data} << {in_off, 3'b000};
    wire [11:0] in_mask  = (12'd1 << seg_nbytes) - 12'd1;
    wire [11:0] in_s     = in_mask << in_off;

    always @(posedge clk) begin
        if (seg_valid) begin
            f_wa[wp[DEPTH_LOG2-1:0]] <= seg_addr[31:2];
            f_n1[wp[DEPTH_LOG2-1:0]] <= in_n1;
            f_nb[wp[DEPTH_LOG2-1:0]] <= in_nb;
            f_d [wp[DEPTH_LOG2-1:0]] <= in_d;
            f_s [wp[DEPTH_LOG2-1:0]] <= in_s;
        end
    end

    // ---- AW side ----
    reg        aw_second;     // next AW is the second burst of segment awp
    reg [7:0]  aw_ahead;      // AW bursts accepted - W bursts started
    reg [7:0]  b_pend;        // AW bursts accepted - B responses
    wire       aw_fire = M_AXI_AWVALID && M_AXI_AWREADY;
    wire       aw_has  = (awp != ivp);   // only segments whose lines are invalidated
    wire [DEPTH_LOG2-1:0] ai = awp[DEPTH_LOG2-1:0];

    // ---- invalidation side ----
    reg        inv_valid;     // inv_line has been invalidated during this busy period
    reg [26:0] inv_line;
    reg        iv_half;       // entry ivp spans two lines and its first is done
    wire       iv_has  = (ivp != wp);
    wire [DEPTH_LOG2-1:0] ii = ivp[DEPTH_LOG2-1:0];
    wire [26:0] iv_first = f_wa[ii][29:3];
    wire [29:0] iv_lastw = f_wa[ii] + {28'd0, f_nb[ii]} - 30'd1;
    wire [26:0] iv_last  = iv_lastw[29:3];

    // ---- W side ----
    reg        w_active;      // inside a burst
    reg [1:0]  w_beat;        // beat index within the segment
    reg [1:0]  w_end;         // last beat index of the current burst
    wire       w_fire  = M_AXI_WVALID && M_AXI_WREADY;
    wire [DEPTH_LOG2-1:0] ri = rp[DEPTH_LOG2-1:0];
    // start a new W burst (its AW has already been accepted)
    wire       w_start = (!M_AXI_WVALID || M_AXI_WREADY) && !w_active &&
                         (aw_ahead != 0) && (rp != wp);

    function [31:0] word_of; input [95:0] d; input [1:0] b;
        word_of = (b == 2'd0) ? d[31:0] : (b == 2'd1) ? d[63:32] : d[95:64];
    endfunction
    function [3:0] strb_of; input [11:0] s; input [1:0] b;
        strb_of = (b == 2'd0) ? s[3:0] : (b == 2'd1) ? s[7:4] : s[11:8];
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wp <= 0; awp <= 0; rp <= 0; ivp <= 0;
            inv_valid <= 1'b0; inv_line <= 27'd0; iv_half <= 1'b0;
            coh_req <= 1'b0; coh_line <= 27'd0;
            aw_second <= 1'b0; aw_ahead <= 0; b_pend <= 0;
            M_AXI_AWVALID <= 1'b0; M_AXI_AWADDR <= 0; M_AXI_AWLEN <= 0;
            M_AXI_WVALID <= 1'b0; M_AXI_WDATA <= 0; M_AXI_WSTRB <= 0; M_AXI_WLAST <= 1'b0;
            w_active <= 1'b0; w_beat <= 0; w_end <= 0;
        end else begin
            if (seg_valid) wp <= wp + 1'b1;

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
            aw_ahead <= aw_ahead + (aw_fire ? 8'd1 : 8'd0) - (w_start ? 8'd1 : 8'd0);

            // AW
            if (M_AXI_AWVALID) begin
                if (M_AXI_AWREADY) M_AXI_AWVALID <= 1'b0;
            end else if (aw_has) begin
                M_AXI_AWVALID <= 1'b1;
                if (!aw_second) begin
                    M_AXI_AWADDR <= {f_wa[ai], 2'b00};
                    M_AXI_AWLEN  <= {6'd0, f_n1[ai]} - 8'd1;
                    if (f_n1[ai] != f_nb[ai]) aw_second <= 1'b1;
                    else awp <= awp + 1'b1;
                end else begin
                    M_AXI_AWADDR <= {f_wa[ai] + {28'd0, f_n1[ai]}, 2'b00};
                    M_AXI_AWLEN  <= {6'd0, f_nb[ai]} - {6'd0, f_n1[ai]} - 8'd1;
                    aw_second <= 1'b0;
                    awp <= awp + 1'b1;
                end
            end

            // W: load the output register whenever it is free or being taken
            if (!M_AXI_WVALID || M_AXI_WREADY) begin
                if (w_active || w_start) begin : nb
                    reg [1:0] e;
                    // a new burst ends at n1-1 (first) or nb-1 (second)
                    e = w_active ? w_end
                                 : ((w_beat == 2'd0) ? f_n1[ri] - 2'd1 : f_nb[ri] - 2'd1);
                    M_AXI_WVALID <= 1'b1;
                    M_AXI_WDATA  <= word_of(f_d[ri], w_beat);
                    M_AXI_WSTRB  <= strb_of(f_s[ri], w_beat);
                    M_AXI_WLAST  <= (w_beat == e);
                    w_end        <= e;
                    if (w_beat == e) begin
                        w_active <= 1'b0;
                        if (e == f_nb[ri] - 2'd1) begin
                            w_beat <= 2'd0;
                            rp     <= rp + 1'b1;
                        end else begin
                            w_beat <= w_beat + 2'd1;
                        end
                    end else begin
                        w_active <= 1'b1;
                        w_beat   <= w_beat + 2'd1;
                    end
                end else begin
                    M_AXI_WVALID <= 1'b0;
                end
            end
        end
    end

    assign idle = (wp == rp) && (wp == awp) && !aw_second && !M_AXI_AWVALID &&
                  !M_AXI_WVALID && (b_pend == 0);
endmodule

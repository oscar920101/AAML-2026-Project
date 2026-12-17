//-----------------------------------------------------------------
// LSU Queue
//-----------------------------------------------------------------

module lsu_queue
#(
    parameter DATASIZE = 32, 
    parameter LENGTH = 32,  // Memory number of queue.
    parameter DEPTH = 8     // Maximal element of queue.
)  
(
    input clk_i,
    input rst_i,
    input [DATASIZE-1:0] data_i,
    input push_i,
    input pop_i,
    
    output [DATASIZE-1:0] data_o,
    output accept_o,                // Push success
    output valid_o                  // Pop success
);

// Timing (105 MHz): pointers and count only need log2 bits (they were 32-bit,
// and full/empty compared all 32 bits on the EX forwarding path). empty /
// full are kept as registered flags, updated from the next count; values
// and behavior are the same as before.
localparam ADDRSIZE = 8;

reg [DATASIZE-1:0] ram_q[LENGTH-1:0];
reg [ADDRSIZE-1:0] wr_ptr;
reg [ADDRSIZE-1:0] rd_ptr;
reg [ADDRSIZE-1:0] count;
reg empty_q, full_q;

wire empty = empty_q;
wire full  = full_q;
wire accept = ~full;
wire valid  = ~empty;

wire do_push = accept && push_i;
wire do_pop  = valid && pop_i;
wire [ADDRSIZE-1:0] count_nx = (do_push && !do_pop) ? count + 1'b1 :
                               (!do_push && do_pop) ? count - 1'b1 : count;

integer i;

assign data_o = ram_q[rd_ptr];
assign accept_o = accept;
assign valid_o = valid;

always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) begin
        wr_ptr <= 0;
        rd_ptr <= 0;
        count  <= 0;
        empty_q <= 1'b1;
        full_q  <= (DEPTH == 0);
        for (i = 0; i < LENGTH; i = i + 1) begin
            ram_q[i] <= 0;
        end
    end else begin
        // Push
        if (accept && push_i) begin
            ram_q[wr_ptr] <= data_i;
            wr_ptr <= (wr_ptr == LENGTH - 1) ? 0 : wr_ptr + 1;
        end

        // Pop
        if (valid && pop_i) begin
            rd_ptr <= (rd_ptr == LENGTH - 1) ? 0 : rd_ptr + 1;
        end

        // Count Element
        count   <= count_nx;
        empty_q <= (count_nx == 0);
        full_q  <= (count_nx == DEPTH);

    end
end

endmodule

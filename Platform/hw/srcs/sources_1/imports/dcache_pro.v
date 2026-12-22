`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
	// cpu_daddr_i's index bits come from one of two registers:
	// cpu_daddr_i[13:5] == (sel ? idx_fast_i : idx_slow_i), where sel is the
	// value idx_fast_nx_i had one cycle earlier. Used only for the RAM index
	// (timing); everything else reads cpu_daddr_i.
	input [8:0] idx_fast_i,
	input [8:0] idx_slow_i,
	input       idx_fast_nx_i,
    input [31:0]cpu_data_i,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output reg [31:0]cpu_data_o,
    output dcache_rdy_o,
	output reg dcache_data_vld_o,
	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input clean_all_i,       // fence.i: write back every dirty line (level, held until clean_done_o)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished

	// NPU hardware coherence: drop line coh_line_i ({tag, index}) from both
	// ways (valid and dirty cleared, no writeback) before the NPU overwrites
	// it. Taken only in IDLE with no CPU request that cycle; MEM.v holds back
	// any request that could arrive during the COH / COH_WR states (see
	// Backend_top.v). coh_ack_o pulses in COH_WR.
	input coh_req_i,
	input [26:0] coh_line_i,
	output coh_ack_o,

	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	reg data_vld;
	
	// way parameter //
	wire [17:0] tag_0,tag_1;
    reg [1:0]cpu_wr;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty;
	reg vld_i;
	reg dty_i;
	wire dty_0,dty_1;           // dirty bits as of this cycle (RAM + late write, see below)
	wire dty_0_r,dty_1_r;       // dirty RAM outputs
    reg [17:0]cache_tag_i;
    reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [17:0]tag_i;
    wire [8:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_wr;
    reg [17:0]hold_tag_i;
    reg [8:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_wb;
	reg hold_flush;
	reg [17:0]hold_tag0;
	reg [17:0]hold_tag1;
	
	// decode address
	assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];
	
    // replacement related parameter  //
    wire lru;                   // LRU bit as of this cycle (RAM + late write)
    wire lru_r;                 // LRU RAM output
	reg do_lru;
    wire is_dty = lru ? dty_1 : dty_0;

    // hit_miss & replacement policy //
    reg data_o_sel;
	wire vld_0,vld_1;           // valid bits as of this cycle (RAM + late write)
	wire vld_0_r,vld_1_r;       // valid RAM outputs
    wire tag_eq0, tag_eq1;      // tag_0 / tag_1 == tag_i (tag_block18b.v)
    wire match1 = vld_1 & tag_eq1;
    wire match0 = vld_0 & tag_eq0;
	wire match = match0 | match1;
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire hit =  comp_mode & match;
    assign hit_o = hit;
	
    
    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: look for a dirty way at walk_idx
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: all 512 sets clean
	parameter COH = 11;         // NPU line invalidation: compare the tags
	parameter COH_WR = 12;      // ...and clear the matching way's valid/dirty
	// After reset: clear valid and dirty of every set (walk_idx 0..511), no
	// write-back. The bits are LUT RAM without a reset, so a reset (the UART
	// DTR reset of `make run`) used to keep the previous program's lines, and
	// the boot ROM's fence.i then wrote its dirty lines over the new image.
	parameter INIT = 13;

    // One-hot, written out by hand (timing, 110 MHz): cs[X] is "in state X", and
    // cs_nx below has the tag compare results only in its last level.
    (* fsm_encoding = "none" *) reg [13:0]cs;
    wire [13:0]cs_nx;

	// NPU invalidation: compare the requested tag with both ways at its index.
	// The compare is registered and the clear lands one cycle later (timing,
	// 100 MHz: tag RAM read -> compare -> dirty RAM write enable did not fit).
	// coh_line_i stays put until coh_ack_o (npu_axi_wr.v).
	wire [17:0] coh_tag = coh_line_i[26:9];
	wire [8:0]  coh_idx = coh_line_i[8:0];
	reg coh_m0, coh_m1;
	always@(posedge clk)begin
		coh_m0 <= vld_0 & (tag_0 == coh_tag);
		coh_m1 <= vld_1 & (tag_1 == coh_tag);
	end
	assign coh_ack_o = cs[COH_WR];

	// fence.i whole-cache writeback walk state
	reg [8:0]walk_idx;
	reg walk_way;
	reg [17:0]walk_tag;
	wire walk_dty0 = vld_0 & dty_0;
	wire walk_dty1 = vld_1 & dty_1;
	assign clean_done_o = cs[CL_DONE];

	wire [8:0] walk_idx_nx = cs[IDLE] ? 9'd0 :
	                         (cs[INIT] || (cs[CL_SCAN] && !(walk_dty0 | walk_dty1))) ? walk_idx + 9'd1 :
	                         walk_idx;

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_idx <= 0;
			walk_way <= 0;
			walk_tag <= 0;
		end
		else begin
			walk_idx <= walk_idx_nx;
			if(cs[CL_SCAN] && (walk_dty0 | walk_dty1))begin
				walk_way <= ~walk_dty0;
				walk_tag <= walk_dty0 ? tag_0 : tag_1;
			end
		end
	end
    //reg skip_wb;
	
	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_tag0        <= 0;
			hold_tag1        <= 0;
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_idx_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_mask        <= 0;
			hold_match0      <= 0;
            hold_match1      <= 0;end
		else if(cs[IDLE])begin 
			hold_tag0        <= tag_0;
			hold_tag1        <= tag_1;
			hold_cpu_wr      <=  cpu_req_wr;
            hold_tag_i       <=  tag_i;
            hold_idx_i       <=  idx_i;
            hold_word_ofs    <=  word_ofs_i;
            hold_data_i      <=  cpu_data_i;
			hold_flush       <=  flush_i;
            hold_wb          <=  writeback_i;
            hold_mask        <=  mask_i; 
            hold_match0      <= match0;
            hold_match1      <= match1;end
    end
    
    // state control //
    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n)
            cs <= 14'd1 << INIT;
        else
            cs <= cs_nx;
    end

	// RAM index (timing). Decoding cs in front of the tag/valid/dirty/LRU
	// address (about 360 loads per bit) was the start of the SoC's critical
	// path, so the selection is registered from the next state instead:
	//   idx_cpu_w0/w1 == cs[IDLE]: read the CPU request's index idx_i
	//   idx_alt       == the index of every other state (same as before):
	//                    hold_idx_i (WM..RECOMP), walk_idx (CL_*), coh_idx (COH*)
	// Each way has its own copy of the select bit, so each way gets its own
	// index mux and net. CL_DONE, EXC and the IDLE->IDLE cases read
	// a don't-care index (nothing is written there).
	// In IDLE, idx_i itself is taken apart again (idx_fast_i / idx_slow_i and a
	// per-way copy of their select), so the whole index is one LUT of
	// registers instead of MEM's address mux followed by this one.
	(* dont_touch = "true" *) reg idx_cpu_w0;
	(* dont_touch = "true" *) reg idx_cpu_w1;
	(* dont_touch = "true" *) reg idx_fast_w0;
	(* dont_touch = "true" *) reg idx_fast_w1;
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			idx_fast_w0 <= 1'b0;
			idx_fast_w1 <= 1'b0;
		end
		else begin
			idx_fast_w0 <= idx_fast_nx_i;
			idx_fast_w1 <= idx_fast_nx_i;
		end
	end
	wire [8:0] idx_i_w0 = idx_fast_w0 ? idx_fast_i : idx_slow_i;
	wire [8:0] idx_i_w1 = idx_fast_w1 ? idx_fast_i : idx_slow_i;
	reg [8:0] idx_alt;
	reg [8:0] idx_alt_nx;
	always@(*)begin
		(* parallel_case *) case(1'b1)   // cs is one-hot
			cs[IDLE]:    idx_alt_nx = clean_all_i ? walk_idx_nx :                         // -> CL_SCAN
			                      (comp_mode | flush_i | writeback_i) ? idx_i :      // -> WM / RM
			                      coh_idx;                                           // -> COH
			cs[CL_SCAN], cs[CL_WM], cs[CL_WMEND], cs[INIT]:
			         idx_alt_nx = walk_idx_nx;
			cs[COH]:     idx_alt_nx = coh_idx;
			default: idx_alt_nx = hold_idx_i;
		endcase
	end
	// (ns == IDLE) for idx_cpu_w0/w1, written for timing like data_vld_f
	// below: the tag compare results enter last. Same function as ns == IDLE
	// from the next-state logic (checked exhaustively):
	//   IDLE: no fence.i walk, and flush/writeback without a dirty match,
	//         or invalidate, or a hit, or no request and no NPU invalidation
	//   WMEND: write done and (failed or a flush/writeback)
	//   RMEND: read done and failed;  RECOMP, CL_DONE, COH_WR, EXC: 1
	//   INIT: last set;  others: 0
	wire dv_idle = cs[IDLE];
	wire dv_fw   = flush_i | writeback_i;
	wire ni_x    = dv_idle & ~clean_all_i & dv_fw;
	wire ni_z    = dv_idle & ~clean_all_i & ~dv_fw & ~invalidate_i & comp_mode;
	wire ni_y    = (dv_idle & ~clean_all_i & ~dv_fw & (invalidate_i | (~comp_mode & ~coh_req_i))) |
	               (cs[WMEND] & wm_complete & (~wm_success | hold_wb | hold_flush)) |
	               (cs[RMEND] & rm_complete & ~rm_success) |
	               cs[RECOMP] | cs[CL_DONE] | cs[COH_WR] | cs[EXC] |
	               (cs[INIT] & (walk_idx == 9'd511));
	wire ns_idle_f = ni_y | (ni_x & ~(match1 & dty_1 | match0 & dty_0)) |
	                 (ni_z & (match0 | match1));
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin             // INIT first: walk_idx (0) through idx_alt
			idx_cpu_w0 <= 1'b0;
			idx_cpu_w1 <= 1'b0;
			idx_alt    <= 0;
		end
		else begin
			idx_cpu_w0 <= ns_idle_f;
			idx_cpu_w1 <= ns_idle_f;
			idx_alt    <= idx_alt_nx;
		end
	end
	wire [8:0] cache_idx_w0 = idx_cpu_w0 ? idx_i_w0 : idx_alt;
	wire [8:0] cache_idx_w1 = idx_cpu_w1 ? idx_i_w1 : idx_alt;
    
	// state transfer //
	//   IDLE: fence.i -> CL_SCAN; flush/writeback -> WM if a dirty way matches;
	//         invalidate or a hit -> IDLE; no request -> COH if the NPU asks;
	//         miss -> WM (dirty victim) or RM
	//   WM -> WMEND -> IDLE (failed, or a flush/writeback) or RM;  RM -> RMEND
	//   -> RECOMP (or IDLE if failed) -> IDLE;  COH -> COH_WR -> IDLE
	//   CL_SCAN -> CL_WM -> CL_WMEND -> CL_SCAN (the other way may be dirty
	//   too), CL_SCAN -> CL_DONE -> IDLE after the last set;  INIT -> IDLE
	// cs_nx[IDLE] is ns_idle_f. (Checked against the former case statement for
	// every state and input: tools/hw_sim/dcache_fsm.)
	wire walk_last = (walk_idx == 9'd511);
	wire ns_dm     = match1 & dty_1 | match0 & dty_0;
	wire ni_zd     = ni_z & is_dty;
	wire ni_zc     = ni_z & ~is_dty;
	wire wmend_rm  = cs[WMEND] & wm_complete & wm_success & ~(hold_wb | hold_flush);
	assign cs_nx[IDLE]     = ns_idle_f;
	assign cs_nx[WM]       = (cs[WM] & ~wm_rdy) | (ni_x & ns_dm) | (ni_zd & ~(match0 | match1));
	assign cs_nx[WMEND]    = (cs[WM] & wm_rdy) | (cs[WMEND] & ~wm_complete);
	assign cs_nx[RM]       = (cs[RM] & ~rm_rdy) | wmend_rm | (ni_zc & ~(match0 | match1));
	assign cs_nx[RMEND]    = (cs[RM] & rm_rdy) | (cs[RMEND] & ~rm_complete);
	assign cs_nx[EXC]      = 1'b0;
	assign cs_nx[RECOMP]   = cs[RMEND] & rm_complete & rm_success;
	assign cs_nx[CL_SCAN]  = (cs[IDLE] & clean_all_i) | (cs[CL_WMEND] & wm_complete) |
	                         (cs[CL_SCAN] & ~(walk_dty0 | walk_dty1) & ~walk_last);
	assign cs_nx[CL_WM]    = (cs[CL_SCAN] & (walk_dty0 | walk_dty1)) | (cs[CL_WM] & ~wm_rdy);
	assign cs_nx[CL_WMEND] = (cs[CL_WM] & wm_rdy) | (cs[CL_WMEND] & ~wm_complete);
	assign cs_nx[CL_DONE]  = cs[CL_SCAN] & ~(walk_dty0 | walk_dty1) & walk_last;
	assign cs_nx[COH]      = cs[IDLE] & ~clean_all_i & ~dv_fw & ~invalidate_i & ~comp_mode & coh_req_i;
	assign cs_nx[COH_WR]   = cs[COH];
	assign cs_nx[INIT]     = cs[INIT] & ~walk_last;

	// lru one cycle late, for the states after a miss (WMEND, RMEND, RECOMP).
	// There the index has been hold_idx_i since the cycle after IDLE and the
	// LRU bit is only written at the end of RECOMP, so lru_q == lru. Using it
	// keeps the LRU RAM read off the data RAM write enables (timing, 95 MHz).
	reg lru_q;
	always@(posedge clk) lru_q <= lru;

	// IDLE's valid/dirty/LRU updates (flush, invalidate, store hit, LRU on a
	// hit) go to the RAMs one cycle late, from registers (timing, 100 MHz: tag
	// RAM read -> tag compare -> these write enables did not fit). The values
	// of this cycle's set are corrected for the pending write (bypass below).
	// No conflict with the other states' writes: an IDLE write only happens
	// when the next state is IDLE or CL_SCAN, and neither writes these bits in
	// its first cycle. The late valid bit is always 0 (flush / invalidate).
	reg [1:0]idle_wr_vld;
	reg [1:0]idle_wr_dty;
	reg idle_dty_i;
	reg idle_do_lru;

    always@(*)begin
		data_vld = 0;
        do_lru = 0;
        vld_i = 0;
        wr_vld = 2'b00;
        cpu_wr = 2'b00;
        dty_i = 0;
        wr_dty = 2'b00;
        mem_wr = 2'b00;
		idle_wr_vld = 2'b00;
		idle_wr_dty = 2'b00;
		idle_dty_i = 0;
		idle_do_lru = 0;
        {exception_saf,exception_laf} = 0;
		(* parallel_case *) case(1'b1)   // cs is one-hot
			cs[IDLE]:  if(flush_i | writeback_i)begin
						idle_wr_vld = flush_i ? {match1& ~dty_1,match0& ~dty_0} : 2'b00;
						data_vld = ns_idle_f;
					end
					else if(invalidate_i) begin
                        idle_wr_vld = {match1,match0};
						idle_wr_dty = {match1,match0};
						data_vld = 1;
					end
					else begin
						// A store writes the way it matched. Not gated by hit
						// (timing, 100 MHz): with no match both bits are 0
						// anyway, and the gate put the other way's tag compare
						// in front of each way's write enables.
						cpu_wr = {cpu_req_wr & match1,cpu_req_wr & match0};
						idle_dty_i = cpu_req_wr;
						idle_wr_dty = cpu_wr;
						idle_do_lru = hit;
						data_vld = hit;
					end
			cs[WMEND]: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {lru_q, ~lru_q};
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i = 0;
						data_vld = ns_idle_f;
					end
				    else if(wm_complete & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			cs[RMEND]: if(rm_complete & rm_success)begin
					    mem_wr = {lru_q, ~lru_q};
						wr_dty = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			cs[CL_WMEND]: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty = {walk_way, ~walk_way};
			cs[COH_WR]: begin         // vld_i = dty_i = 0: clear both bits of a matching way
						wr_vld = {coh_m1, coh_m0};
						wr_dty = {coh_m1, coh_m0};
					end
			cs[INIT]:   begin         // vld_i = dty_i = 0: clear both ways of set walk_idx
						wr_vld = 2'b11;
						wr_dty = 2'b11;
					end
			cs[RECOMP]: begin
                        //cpu_wr = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        cpu_wr = {lru_q & hold_cpu_wr, ~lru_q & hold_cpu_wr};
                        do_lru = 1;
                        dty_i  = hold_cpu_wr;
                        wr_dty = cpu_wr;
						data_vld = 1;
			        end            
		endcase
	end
	
	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input
	always@(*)begin
		if(cs[IDLE])begin
			cache_tag_i = tag_i;
			cache_ofs_i = word_ofs_i;
			cache_mask = mask_i;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = cpu_data_i;end
		else if(cs[WM])begin //RO cache, tag & data
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs[WMEND])begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs[RM])begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs[RMEND])begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
		else if(cs[CL_SCAN] || cs[CL_WM] || cs[CL_WMEND])begin
			cache_tag_i = walk_tag;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs[COH] || cs[COH_WR])begin
			cache_tag_i = coh_tag;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs[RECOMP])begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = hold_data_i;end
		else begin
			cache_tag_i = 0;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
	end
	
	
	// WM/RM setting
	always@(*)begin
       rm_vld = 0;
       wm_vld = 0;
       wm_data = 0;
       mem_addr = 0;
	   if(cs[WM])begin
	       wm_vld = 1;
			if(hold_flush | hold_wb)begin
			   wm_data = hold_match1 ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_match1 ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_match1 ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
			else begin
			   // lru_q (timing, 105 MHz: LRU RAM read -> victim -> 256-bit
			   // mux -> bridge WDATA). Equal to lru in every WM cycle: IDLE
			   // chose WM from the LRU of hold_idx_i's set (the request's
			   // index), and no LRU write happens between that IDLE cycle and
			   // RECOMP (a miss does no IDLE LRU update).
			   wm_data = lru_q ? mem_data_o1 : mem_data_o0;
			   mem_addr = {lru_q ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
	   end
	   else if(cs[CL_WM])begin
	       wm_vld = 1;
	       wm_data = walk_way ? mem_data_o1 : mem_data_o0;
	       mem_addr = {walk_tag, walk_idx, 5'd0};
	   end
	   else if(cs[RM])begin
	       rm_vld = 1;
	       mem_addr = {hold_tag_i,hold_idx_i,5'd0};
	   end
    end

	// data_vld written for timing (95 MHz, -0.008 ns on tag RAM -> tag compare
	// -> next state -> data_vld): the state and request terms are formed
	// first, and the tag compare results (match0/1, dty_0/1) enter only at
	// the end, instead of through the next-state logic. Same function as
	// data_vld in the case statement above (checked exhaustively over every
	// state and input combination):
	//   IDLE, flush/writeback: no dirty match and no fence.i walk (ns == IDLE)
	//   IDLE, invalidate: 1;  IDLE, otherwise: hit
	//   WMEND: write done, successful, and a flush/writeback (ns == IDLE)
	//   RECOMP: 1;  every other state: 0
	wire dv_x    = dv_idle & dv_fw & ~clean_all_i;
	wire dv_z    = dv_idle & ~dv_fw & ~invalidate_i & comp_mode;
	wire dv_y    = (dv_idle & ~dv_fw & invalidate_i) | cs[RECOMP] |
	               (cs[WMEND] & wm_complete & wm_success & (hold_wb | hold_flush));
	wire data_vld_f = dv_y | (dv_x & ~(match1 & dty_1 | match0 & dty_0)) |
	                  (dv_z & (match0 | match1));

	// output logic
    assign dcache_rdy_o = cs[IDLE];
    
	// Way select for the load data (timing). cpu_data_o is only read on the
	// cycle dcache_data_vld_o is high, i.e. one cycle after data_vld, when the
	// data BRAMs return the word read at that cycle's index. data_o_sel is
	// that same cycle's match1 (the old code recomputed it from the tag RAMs
	// at the held address, which gives the same way: tags are not written
	// in IDLE or RECOMP, the only states that set data_vld for a read).
    always@(posedge clk or negedge rst_n)begin
        if(!rst_n)
            data_o_sel <= 0;
        else
			data_o_sel <= match1;
    end

	// Load data (timing, 100 MHz): way and word are picked by one 16:1 mux
	// from both ways' whole lines, with registered selects: data_o_sel (above)
	// and the word offset of the cycle the RAMs were read (cache_ofs_i, the
	// request's offset in IDLE and hold_word_ofs in RECOMP). The old 8:1 word
	// mux in each way followed by a 2:1 way mux was three LUT levels.
	reg [2:0] rd_word_q;
	always@(posedge clk) rd_word_q <= cache_ofs_i;
	wire [511:0] rd_lines = {mem_data_o1, mem_data_o0};
    always@(*)begin
            cpu_data_o = rd_lines[{data_o_sel, rd_word_q} * 32 +: 32];
    end
	
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			dcache_data_vld_o <= 0;
		else
			dcache_data_vld_o <= data_vld_f;
	end
    

    
	// Late IDLE metadata write (see idle_wr_vld above)
	reg [1:0]lw_vld, lw_dty;
	reg lw_lru;
	reg [8:0]lw_idx_w0, lw_idx_w1;
	reg lw_dty_d, lw_lru_d;
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			lw_vld <= 2'b00;
			lw_dty <= 2'b00;
			lw_lru <= 1'b0;
		end
		else begin
			lw_vld <= idle_wr_vld;
			lw_dty <= idle_wr_dty;
			lw_lru <= idle_do_lru;
		end
	end
	always@(posedge clk)begin
		lw_idx_w0 <= cache_idx_w0;
		lw_idx_w1 <= cache_idx_w1;
		lw_dty_d  <= idle_dty_i;
		lw_lru_d  <= ~lru;
	end

	// bypass: this cycle's set has a pending late write
	wire byp_w0 = (lw_idx_w0 == cache_idx_w0);
	wire byp_w1 = (lw_idx_w1 == cache_idx_w1);
	assign vld_0 = vld_0_r & ~(lw_vld[0] & byp_w0);
	assign vld_1 = vld_1_r & ~(lw_vld[1] & byp_w1);
	assign dty_0 = (lw_dty[0] & byp_w0) ? lw_dty_d : dty_0_r;
	assign dty_1 = (lw_dty[1] & byp_w1) ? lw_dty_d : dty_1_r;
	assign lru   = (lw_lru & byp_w0) ? lw_lru_d : lru_r;

	// RAM write ports: the late write, or the other states' own writes
	wire lw_w0 = lw_vld[0] | lw_dty[0] | lw_lru;
	wire lw_w1 = lw_vld[1] | lw_dty[1];
	wire [8:0] vd_widx_w0 = lw_w0 ? lw_idx_w0 : cache_idx_w0;
	wire [8:0] vd_widx_w1 = lw_w1 ? lw_idx_w1 : cache_idx_w1;
	wire [1:0] vld_we = lw_vld | wr_vld;
	wire [1:0] dty_we = lw_dty | wr_dty;
	wire vld_wd = (|lw_vld) ? 1'b0 : vld_i;
	wire dty_wd = (|lw_dty) ? lw_dty_d : dty_i;
	wire lru_we = lw_lru | do_lru;
	wire lru_wd = lw_lru ? lw_lru_d : ~lru;

    // instance construction //
    lru_1b lru_arr(clk, lru_we, vd_widx_w0, lru_wd, cache_idx_w0, lru_r);

    way_32Bx512 way0(
        .clk(clk),
        .cpu_wr(cpu_wr[0]),
        .mem_wr(mem_wr[0]),
		.wr_vld(vld_we[0]),
		.wr_dty(dty_we[0]),
		.vld_i(vld_wd),
		.dty_i(dty_wd),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_w0),
        .vd_windex(vd_widx_w0),
        .word_offset(cache_ofs_i),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .mem_data_o(mem_data_o0),
        .vld_o(vld_0_r),
        .dty_o(dty_0_r),
        .cmp_i(tag_i),
        .match_o(tag_eq0),
        .tag_o(tag_0)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .cpu_wr(cpu_wr[1]),
        .mem_wr(mem_wr[1]),
		.wr_vld(vld_we[1]),
		.wr_dty(dty_we[1]),
		.vld_i(vld_wd),
		.dty_i(dty_wd),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_w1),
        .vd_windex(vd_widx_w1),
        .word_offset(cache_ofs_i),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .mem_data_o(mem_data_o1),
        .vld_o(vld_1_r),
        .dty_o(dty_1_r),
        .cmp_i(tag_i),
        .match_o(tag_eq1),
        .tag_o(tag_1)
    );
endmodule

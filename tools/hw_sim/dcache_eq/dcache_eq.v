// new and reference D-cache side by side (run.sh)
module dcache_eq(
    input  clk,
    input  rst_n,
    input [31:0] cpu_daddr_i,
    input [8:0] idx_fast_i,
    input [8:0] idx_slow_i,
    input  idx_fast_nx_i,
    input [31:0] cpu_data_i,
    input [3:0] mask_i,
    input  cpu_req_wr,
    input  cpu_req_rd,
    input  invalidate_i,
    input  flush_i,
    input  writeback_i,
    input  clean_all_i,
    input  coh_req_i,
    input [26:0] coh_line_i,
    input  rm_rdy,
    input [255:0] rm_data,
    input  rm_success,
    input  rm_complete,
    input  wm_rdy,
    input  wm_success,
    input  wm_complete,
    output [31:0] cpu_data_o,
    output  dcache_rdy_o,
    output  dcache_data_vld_o,
    output [1:0] d_exception,
    output  hit_o,
    output  clean_done_o,
    output  coh_ack_o,
    output [31:0] mem_addr,
    output  rm_vld,
    output [255:0] wm_data,
    output  wm_vld,
    output [31:0] diff
);
    wire [31:0] r_cpu_data_o;
    wire  r_dcache_rdy_o;
    wire  r_dcache_data_vld_o;
    wire [1:0] r_d_exception;
    wire  r_hit_o;
    wire  r_clean_done_o;
    wire  r_coh_ack_o;
    wire [31:0] r_mem_addr;
    wire  r_rm_vld;
    wire [255:0] r_wm_data;
    wire  r_wm_vld;
    dcache_pro u_new (.clk(clk), .rst_n(rst_n), .cpu_daddr_i(cpu_daddr_i), .idx_fast_i(idx_fast_i), .idx_slow_i(idx_slow_i), .idx_fast_nx_i(idx_fast_nx_i), .cpu_data_i(cpu_data_i), .mask_i(mask_i), .cpu_req_wr(cpu_req_wr), .cpu_req_rd(cpu_req_rd), .cpu_data_o(cpu_data_o), .dcache_rdy_o(dcache_rdy_o), .dcache_data_vld_o(dcache_data_vld_o), .d_exception(d_exception), .hit_o(hit_o), .invalidate_i(invalidate_i), .flush_i(flush_i), .writeback_i(writeback_i), .clean_all_i(clean_all_i), .clean_done_o(clean_done_o), .coh_req_i(coh_req_i), .coh_line_i(coh_line_i), .coh_ack_o(coh_ack_o), .mem_addr(mem_addr), .rm_rdy(rm_rdy), .rm_data(rm_data), .rm_success(rm_success), .rm_complete(rm_complete), .rm_vld(rm_vld), .wm_rdy(wm_rdy), .wm_data(wm_data), .wm_vld(wm_vld), .wm_success(wm_success), .wm_complete(wm_complete));
    ref_dcache_pro u_ref (.clk(clk), .rst_n(rst_n), .cpu_daddr_i(cpu_daddr_i), .idx_fast_i(idx_fast_i), .idx_slow_i(idx_slow_i), .idx_fast_nx_i(idx_fast_nx_i), .cpu_data_i(cpu_data_i), .mask_i(mask_i), .cpu_req_wr(cpu_req_wr), .cpu_req_rd(cpu_req_rd), .cpu_data_o(r_cpu_data_o), .dcache_rdy_o(r_dcache_rdy_o), .dcache_data_vld_o(r_dcache_data_vld_o), .d_exception(r_d_exception), .hit_o(r_hit_o), .invalidate_i(invalidate_i), .flush_i(flush_i), .writeback_i(writeback_i), .clean_all_i(clean_all_i), .clean_done_o(r_clean_done_o), .coh_req_i(coh_req_i), .coh_line_i(coh_line_i), .coh_ack_o(r_coh_ack_o), .mem_addr(r_mem_addr), .rm_rdy(rm_rdy), .rm_data(rm_data), .rm_success(rm_success), .rm_complete(rm_complete), .rm_vld(r_rm_vld), .wm_rdy(wm_rdy), .wm_data(r_wm_data), .wm_vld(r_wm_vld), .wm_success(wm_success), .wm_complete(wm_complete));
    assign diff = {21'd0, (cpu_data_o !== r_cpu_data_o), (dcache_rdy_o !== r_dcache_rdy_o), (dcache_data_vld_o !== r_dcache_data_vld_o), (d_exception !== r_d_exception), (hit_o !== r_hit_o), (clean_done_o !== r_clean_done_o), (coh_ack_o !== r_coh_ack_o), (mem_addr !== r_mem_addr), (rm_vld !== r_rm_vld), (wm_data !== r_wm_data), (wm_vld !== r_wm_vld)};
endmodule

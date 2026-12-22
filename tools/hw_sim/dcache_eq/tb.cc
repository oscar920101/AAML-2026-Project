// Random traffic for dcache_eq.v (run.sh). Few tags and sets, so hits,
// conflict misses, dirty victims, flushes, fence.i walks and NPU
// invalidations all happen often. Requests keep the pipeline's rules: a miss
// holds the request until the data comes, no request while the cache is busy.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "Vdcache_eq.h"
int main(int c, char** v) {
  long n = c > 1 ? atol(v[1]) : 1000000; std::mt19937 r(c > 2 ? atoi(v[2]) : 1);
  auto p = [&](int k) { return (int)(r() % k) == 0; };
  auto* d = new Vdcache_eq; d->rst_n = 0; d->clk = 0; d->eval();
  long bad = 0, hits = 0, rd = 0, rm = 0, wm = 0, coh = 0, cl = 0, vld = 0; bool clean = false, fast = false;
  int mix = 0;
  for (long t = 0; t < n; t++) {
    d->clk = 0; d->rst_n = t > 4 && !(t % 2000003 == 0);
    if (t % 4096 == 0) mix = r() % 4;
    uint32_t set = mix == 3 ? r() % 512 : (r() % 3) * 255 + r() % 2, tag = r() % 4 + (p(3) ? 0x20000 : 0);
    if (p(64)) tag = r() & 0x3ffff;
    uint32_t a = tag << 14 | set << 5 | (r() & 31);
    int k = r() % 16;
    d->cpu_daddr_i = a; d->cpu_data_i = r(); d->mask_i = r();
    d->cpu_req_rd = k < 6; d->cpu_req_wr = k >= 6 && k < 11;
    d->flush_i = k == 11 && p(2); d->writeback_i = k == 12 && p(2); d->invalidate_i = k == 13 && p(2);
    if (mix == 1 && p(8)) { d->flush_i = p(2); d->writeback_i = p(2); d->invalidate_i = p(2); }  // any mix
    if (!clean && p(20000)) clean = true;
    d->clean_all_i = clean;
    // index parts: cpu_daddr_i[13:5] = sel ? fast : slow, sel = last cycle's idx_fast_nx_i
    d->idx_fast_i = fast ? set : r() & 511; d->idx_slow_i = fast ? r() & 511 : set;
    bool nx = p(2); d->idx_fast_nx_i = nx;
    d->coh_req_i = p(3); if (!d->coh_req_i || p(8)) d->coh_line_i = tag << 9 | set;
    d->rm_rdy = p(2); d->wm_rdy = p(2); d->rm_complete = p(3); d->wm_complete = p(3);
    d->rm_success = !p(16); d->wm_success = !p(16);
    for (int i = 0; i < 8; i++) d->rm_data[i] = r();
    d->eval();
    if (d->diff && t > 4) { if (bad++ < 10) printf("DIFF cycle %ld outputs %08x\n", t, d->diff); }
    hits += d->hit_o; rm += d->rm_vld && d->rm_rdy; wm += d->wm_vld && d->wm_rdy; coh += d->coh_ack_o; vld += d->dcache_data_vld_o; rd += d->cpu_req_rd;
    if (d->clean_done_o) { clean = false; cl++; }
    d->clk = 1; d->eval(); fast = d->rst_n && nx;
    if (d->diff && t > 4 && bad++ < 10) printf("DIFF (high) cycle %ld outputs %08x\n", t, d->diff);
  }
  printf("%s cycles %ld diffs %ld | hits %ld data_valid %ld line reads %ld writes %ld coh acks %ld fence.i walks %ld\n",
         bad ? "DCACHE_DIFFERENT" : "DCACHE_SAME", n, bad, hits, vld, rm, wm, coh, cl);
  return bad != 0;
}

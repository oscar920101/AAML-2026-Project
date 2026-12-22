// Fast NPU testbench (Verilator), same vectors as tb_npu.v.
//   tb [first last]   env: LAT read latency (cycles, default 40), MAXOUT memory-side
//   outstanding reads (default 64), STALL=1 random stalls, SEED
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <vector>
#include "VNPU.h"
#include "verilated.h"
static std::vector<uint32_t> hex(const char* f) {
  std::vector<uint32_t> v; FILE* p = fopen(f, "r"); char b[64];
  while (fgets(b, 64, p)) v.push_back(strtoul(b, 0, 16)); fclose(p); return v; }
struct Rq { uint32_t a; int n; uint64_t t; };
int main(int argc, char** argv) {
  auto env = [](const char* n, int d) { const char* e = getenv(n); return e ? atoi(e) : d; };
  const int LAT = env("LAT", 40), MO = env("MAXOUT", 64), STALL = env("STALL", 0);
  std::mt19937 rng(env("SEED", 1));
  const uint32_t MS = 1u << 25, MK = MS - 1;
  std::vector<uint8_t> mem(MS, 0);
  { FILE* p = fopen("mem.hex", "r"); unsigned a, v; while (fscanf(p, " @%x %x", &a, &v) == 2) mem[a] = v; fclose(p); }
  auto cfg = hex("cfg.hex"), ex = hex("exp.hex");
  const int nc = cfg.size() / 35, c0 = argc > 1 ? atoi(argv[1]) : 0, c1 = argc > 2 ? atoi(argv[2]) : nc - 1;
  VNPU* d = new VNPU; uint64_t cyc = 0; int errs = 0;
  std::deque<Rq> rq, wq; Rq rc{0, 0, 0}, wc{0, 0, 0}; int bp = 0; uint64_t nrd = 0, nar = 0;
  std::vector<uint8_t> inv(MS / 32, 0); bool prev_ack = false;
  d->rst_n = 0; d->clk = 0; d->NPU_start = 0;
  auto R = [&](int m) { return STALL ? (int)(rng() % m) : -1; };
  auto tick = [&]() {
    // inputs are set for this cycle from registered state: sample outputs before the edge
    d->eval();
    bool arf = d->M_AXI_ARVALID && d->M_AXI_ARREADY, rf = d->M_AXI_RVALID && d->M_AXI_RREADY;
    bool awf = d->M_AXI_AWVALID && d->M_AXI_AWREADY, wf = d->M_AXI_WVALID && d->M_AXI_WREADY;
    bool bf = d->M_AXI_BVALID && d->M_AXI_BREADY, cf = d->coh_req_o && d->coh_ack_i;
    if (arf) { uint32_t a = d->M_AXI_ARADDR; int n = d->M_AXI_ARLEN + 1; nar++; nrd += n;
      if ((a & 3) || (a & 4095) + 4 * n > 4096) { printf("ERROR AR %x %d\n", a, n); errs++; }
      rq.push_back({a & MK, n, cyc + LAT}); }
    if (awf) { uint32_t a = d->M_AXI_AWADDR; int n = d->M_AXI_AWLEN + 1;
      if ((a & 3) || (a & 4095) + 4 * n > 4096) { printf("ERROR AW %x %d\n", a, n); errs++; }
      for (uint32_t l = (a & MK) >> 5; l <= ((a & MK) + 4 * n - 1) >> 5; ++l)
        if (l < inv.size() && !inv[l]) { printf("ERROR write before invalidate %x\n", a); errs++; }
      wq.push_back({a & MK, n, 0}); }
    if (cf) inv[d->coh_line_o & (MS / 32 - 1)] = 1;
    if (rf) { rc.a += 4; rc.n--; }
    if (wf) { if (!wc.n) { printf("ERROR W without AW\n"); errs++; }
      for (int i = 0; i < 4; ++i) if (d->M_AXI_WSTRB >> i & 1) mem[wc.a + i] = d->M_AXI_WDATA >> (8 * i);
      if ((wc.n == 1) != (bool)d->M_AXI_WLAST) { printf("ERROR WLAST\n"); errs++; }
      wc.a += 4; if (!--wc.n) bp++; }
    if (bf) bp--;
    bool rhold = d->M_AXI_RVALID && !rf;
    d->clk = 1; d->eval(); d->clk = 0; cyc++;
    if (!rc.n && !rq.empty() && rq.front().t <= cyc) { rc = rq.front(); rq.pop_front(); }
    if (!wc.n && !wq.empty()) { wc = wq.front(); wq.pop_front(); }
    d->M_AXI_RVALID = rc.n && (rhold || R(4) != 0);
    if (rc.n) { uint32_t a = rc.a; d->M_AXI_RDATA = mem[a] | mem[a + 1] << 8 | mem[a + 2] << 16 | (uint32_t)mem[a + 3] << 24; }
    d->M_AXI_RLAST = rc.n == 1;
    d->M_AXI_ARREADY = (int)rq.size() + (rc.n > 0) < MO && R(2) != 0;
    d->M_AXI_AWREADY = wq.size() < 60 && R(2) != 0;
    d->M_AXI_WREADY = wc.n && R(4) != 0;
    d->M_AXI_BVALID = bp > 0;
    prev_ack = d->coh_req_o && !cf && R(4) <= 0; d->coh_ack_i = prev_ack;
  };
  for (int i = 0; i < 5; ++i) tick(); d->rst_n = 1; for (int i = 0; i < 5; ++i) tick();
  auto cmd = [&](int f3, uint32_t f7, uint32_t a, uint32_t b) -> uint32_t {
    d->funct3_i = f3; d->funct7_i = f7; d->rs1_i = a; d->rs2_i = b; d->NPU_start = 1; tick(); d->NPU_start = 0;
    long g = 0; while (!d->NPU_done) { tick(); if (++g > 20000000) { printf("TIMEOUT\n"); exit(2); } }
    uint32_t r = d->NPU_out; return r; };
  size_t eo = 0; uint64_t tot = 0;
  for (int c = 0; c < nc; ++c) {
    const uint32_t* q = &cfg[c * 35];
    if (c >= c0 && c <= c1) {
      for (int r = 0; r < 32; r += 2) if (cmd(0, r, q[r], q[r + 1]) != q[r] + q[r + 1] + r) { printf("REGW ret\n"); errs++; }
      std::fill(inv.begin(), inv.end(), 0); uint64_t r0 = nrd, a0 = nar;
      cmd(1, q[34], 0, 0); uint32_t cy = cmd(2, 0, 0, 0); tot += cy; int bad = 0;
      const uint32_t st = cmd(3, 0, 0, 0);
      if (st & 1) { printf("  case %d busy after WAIT\n", c); ++bad; }
      if (q[34] == 1 && (q[30] & 1) && (st >> 16) != (q[30] >> 16)) { printf("  case %d min/max %08x exp %08x\n", c, st, q[30]); ++bad; }
      for (uint32_t i = 0; i < q[33]; ++i) if (mem[q[32] + i] != (uint8_t)ex[eo + i]) {
        if (bad++ < 4) printf("  case %d @%u got %02x exp %02x\n", c, i, mem[q[32] + i], ex[eo + i]); }
      if (bad || c1 - c0 < 40) printf("case %d op=%u M=%u K=%u N=%u flags=%x cycles=%u beats=%lu reqs=%lu bad=%d\n",
        c, q[34], q[8], q[9], q[10], q[7], cy, (unsigned long)(nrd - r0), (unsigned long)(nar - a0), bad);
      errs += bad;
    }
    eo += q[33];
  }
  printf("%s cases %d..%d total cycles %lu errors %d\n", errs ? "FAILED" : "ALL TESTS PASSED", c0, c1, (unsigned long)tot, errs);
  return errs != 0;
}

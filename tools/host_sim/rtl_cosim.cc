// RTL co-simulation (make cosim): every NPU launch also runs on the Verilated
// RTL against the same memory, before the C model does it. The RTL's writes
// are kept aside and compared with memory after the C model ran, so this
// checks the RTL on the real workload and gives its cycle count per launch
// (with a simple AXI / DDR model; no CPU time). Needs a non-PIE build: all
// tensors, tables and LUTs are static, so their addresses fit in 32 bits.
//   env: COSIM_LAT read latency (default 45), COSIM_MO outstanding reads (16),
//        COSIM_GAP idle cycles per read burst (0), COSIM_WLAT cycles per write burst (4)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>
#include "VNPU.h"
#include "verilated.h"
#include "npu.h"
namespace {
int env(const char* n, int d) { const char* e = getenv(n); return e ? atoi(e) : d; }
struct Rq { uint32_t a; int n; uint64_t t; };
struct Wr { uint32_t a, d; uint8_t s; };
VNPU* d = nullptr;
uint64_t cyc = 0, beats = 0, reqs = 0, wbursts = 0;
std::deque<Rq> rq, wq;
Rq rc{0, 0, 0}, wc{0, 0, 0};
int bp = 0, wcool = 0, rcool = 0;
std::vector<Wr> writes;
int LAT, MO, GAP, WLAT;
uint32_t tab32[4096];
uint64_t total = 0;
uint32_t g_status = 0;
void tick() {
  d->eval();
  const bool arf = d->M_AXI_ARVALID && d->M_AXI_ARREADY, rf = d->M_AXI_RVALID && d->M_AXI_RREADY;
  const bool awf = d->M_AXI_AWVALID && d->M_AXI_AWREADY, wf = d->M_AXI_WVALID && d->M_AXI_WREADY;
  const bool bf = d->M_AXI_BVALID && d->M_AXI_BREADY, cf = d->coh_req_o && d->coh_ack_i;
  if (arf) { rq.push_back({d->M_AXI_ARADDR, d->M_AXI_ARLEN + 1, cyc + LAT}); ++reqs; beats += d->M_AXI_ARLEN + 1; }
  if (awf) { wq.push_back({d->M_AXI_AWADDR, d->M_AXI_AWLEN + 1, 0}); ++wbursts; }
  if (rf) { rc.a += 4; if (!--rc.n) rcool = GAP; }
  if (wf) { writes.push_back({wc.a, d->M_AXI_WDATA, d->M_AXI_WSTRB}); wc.a += 4; if (!--wc.n) { ++bp; wcool = WLAT; } }
  if (bf) --bp;
  d->clk = 1; d->eval(); d->clk = 0; ++cyc;
  if (rcool) --rcool;
  if (wcool) --wcool;
  if (!rc.n && !rcool && !rq.empty() && rq.front().t <= cyc) { rc = rq.front(); rq.pop_front(); }
  if (!wc.n && !wcool && !wq.empty()) { wc = wq.front(); wq.pop_front(); }
  d->M_AXI_RVALID = rc.n != 0;
  if (rc.n) d->M_AXI_RDATA = *(const uint32_t*)(uintptr_t)rc.a;
  d->M_AXI_RLAST = rc.n == 1;
  d->M_AXI_ARREADY = (int)rq.size() + (rc.n > 0) < MO;
  d->M_AXI_AWREADY = wq.size() < 4;
  d->M_AXI_WREADY = wc.n != 0;
  d->M_AXI_BVALID = bp > 0;
  static int ca = 0;
  ca = d->coh_req_o && !cf ? ca + 1 : 0;
  d->coh_ack_i = ca >= 3;
}
uint32_t cmd(int f3, uint32_t f7, uint32_t a, uint32_t b) {
  d->funct3_i = f3; d->funct7_i = f7; d->rs1_i = a; d->rs2_i = b; d->NPU_start = 1; tick(); d->NPU_start = 0;
  for (long g = 0; !d->NPU_done; ++g) { tick(); if (g > 5000000) { fprintf(stderr, "COSIM TIMEOUT\n"); exit(2); } }
  return d->NPU_out;
}
uint32_t a32(uintptr_t v) { if ((uint64_t)v >> 32 && (int64_t)v != (int32_t)v) { fprintf(stderr, "COSIM: 64-bit address\n"); exit(2); } return (uint32_t)v; }
}  // namespace
void rtl_begin(int op, const uintptr_t* regs) {
  if (!d) {
    LAT = env("COSIM_LAT", 45); MO = env("COSIM_MO", 16); GAP = env("COSIM_GAP", 0); WLAT = env("COSIM_WLAT", 4);
    d = new VNPU; d->clk = 0; d->rst_n = 0; d->NPU_start = 0;
    for (int i = 0; i < 5; ++i) tick();
    d->rst_n = 1; for (int i = 0; i < 5; ++i) tick();
  }
  uint32_t r[32];
  for (int i = 0; i < 32; ++i) {
    r[i] = (uint32_t)regs[i];
    if ((int64_t)regs[i] != (int32_t)regs[i] && regs[i] >> 32) fprintf(stderr, "COSIM: op %d reg %d is a 64-bit address\n", op, i);
  }
  if (op == NPU_OP_LN && (r[7] & NPU_LN_A_ROWS)) {   // the address table has 64-bit entries here
    for (uint32_t i = 0; i < r[8]; ++i) tab32[i] = a32(((const uintptr_t*)regs[9])[i]);
    r[9] = a32((uintptr_t)tab32);
  }
  writes.clear(); beats = reqs = wbursts = 0;
  for (int i = 0; i < 32; i += 2) cmd(0, i, r[i], r[i + 1]);
  cmd(1, op, 0, 0);
  const uint32_t cy = cmd(2, 0, 0, 0);
  total += cy;
  g_status = cmd(3, 0, 0, 0);
  printf("COSIM op=%d M=%u K=%u N=%u flags=%x cycles=%u beats=%lu reqs=%lu wb=%lu\n", op, r[8], op == 1 ? r[9] : 0, r[10], r[7], cy,
         (unsigned long)beats, (unsigned long)reqs, (unsigned long)wbursts);
}
void rtl_end(uint32_t status) {
  int bad = g_status != status;
  for (const Wr& w : writes) {
    for (int i = 0; i < 4; ++i)
      if ((w.s >> i & 1) && *(const uint8_t*)(uintptr_t)(w.a + i) != (uint8_t)(w.d >> (8 * i))) ++bad;
  }
  if (bad) { printf("COSIM MISMATCH %d bytes\n", bad); fprintf(stderr, "COSIM MISMATCH\n"); }
}
struct TotalAtExit { ~TotalAtExit() { printf("COSIM total %lu\n", (unsigned long)total); } } g_t;

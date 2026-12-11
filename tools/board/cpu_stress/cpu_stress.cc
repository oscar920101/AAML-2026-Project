// CPU stress test for CPU / cache changes (run by tools/board/cpu_stress/run.sh).
// Checksums of
//   1. M-extension results (MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM), including
//      corner operands (0, -1, INT_MIN, INT_MAX) and dependent chains;
//   2. mixed-width stores and loads with immediate reuse, over a buffer 8x the
//      D-cache (evictions, same set with another tag, whole lines);
//   3. control flow: recursion deeper than the return-address stack,
//      indirect calls, data-dependent branches.
// On the board it runs from a temporary lab-menu item ('z'); built on the
// host (no __riscv) the same file prints the expected values. Golden tests
// can pass while a CPU change breaks an instruction pattern BERT does not
// use; this catches that.
#include <stdint.h>
#include <stdio.h>

namespace {

uint32_t g_seed;
uint32_t rnd() {
  g_seed ^= g_seed << 13;
  g_seed ^= g_seed >> 17;
  g_seed ^= g_seed << 5;
  return g_seed;
}

#if defined(__riscv)
#define RV_OP(name, a, b) ({ uint32_t r_; __asm__ volatile(#name " %0,%1,%2" : "=r"(r_) : "r"(a), "r"(b)); r_; })
uint32_t op_mul(uint32_t a, uint32_t b) { return RV_OP(mul, a, b); }
uint32_t op_mulh(uint32_t a, uint32_t b) { return RV_OP(mulh, a, b); }
uint32_t op_mulhsu(uint32_t a, uint32_t b) { return RV_OP(mulhsu, a, b); }
uint32_t op_mulhu(uint32_t a, uint32_t b) { return RV_OP(mulhu, a, b); }
uint32_t op_div(uint32_t a, uint32_t b) { return RV_OP(div, a, b); }
uint32_t op_divu(uint32_t a, uint32_t b) { return RV_OP(divu, a, b); }
uint32_t op_rem(uint32_t a, uint32_t b) { return RV_OP(rem, a, b); }
uint32_t op_remu(uint32_t a, uint32_t b) { return RV_OP(remu, a, b); }
#else
uint32_t op_mul(uint32_t a, uint32_t b) { return a * b; }
uint32_t op_mulh(uint32_t a, uint32_t b) {
  return (uint32_t)(((int64_t)(int32_t)a * (int64_t)(int32_t)b) >> 32);
}
uint32_t op_mulhsu(uint32_t a, uint32_t b) {
  return (uint32_t)(((__int128)(int32_t)a * (__int128)(uint64_t)b) >> 32);
}
uint32_t op_mulhu(uint32_t a, uint32_t b) { return (uint32_t)(((uint64_t)a * b) >> 32); }
uint32_t op_div(uint32_t a, uint32_t b) {
  if (b == 0) return 0xffffffffu;
  if ((int32_t)a == INT32_MIN && (int32_t)b == -1) return a;
  return (uint32_t)((int32_t)a / (int32_t)b);
}
uint32_t op_divu(uint32_t a, uint32_t b) { return b == 0 ? 0xffffffffu : a / b; }
uint32_t op_rem(uint32_t a, uint32_t b) {
  if (b == 0) return a;
  if ((int32_t)a == INT32_MIN && (int32_t)b == -1) return 0;
  return (uint32_t)((int32_t)a % (int32_t)b);
}
uint32_t op_remu(uint32_t a, uint32_t b) { return b == 0 ? a : a % b; }
#endif

uint32_t pick_operand() {
  const uint32_t r = rnd();
  switch (r & 7) {
    case 0: return 0;
    case 1: return 0xffffffffu;
    case 2: return 0x80000000u;
    case 3: return 0x7fffffffu;
    case 4: return r >> 20;          // small
    default: return rnd();
  }
}

__attribute__((noinline)) uint32_t rec_mix(uint32_t n, uint32_t x) {
  if (n == 0) return x ^ 0x5a5a5a5au;
  uint32_t r = rec_mix(n - 1, x * 3u + n);
  if ((r ^ x) & 1) r += rec_mix(n >> 2, r);
  return r * 7u + n;
}
__attribute__((noinline)) uint32_t fn0(uint32_t x) { return x + 1u; }
__attribute__((noinline)) uint32_t fn1(uint32_t x) { return x ^ 0xdeadbeefu; }
__attribute__((noinline)) uint32_t fn2(uint32_t x) { return rec_mix(x & 7u, x); }
__attribute__((noinline)) uint32_t fn3(uint32_t x) { return fn0(fn1(x)) * 3u; }
uint32_t (*const volatile kFns[4])(uint32_t) = {fn0, fn1, fn2, fn3};

constexpr uint32_t kBufBytes = 256 * 1024;  // 8x the D-cache: evictions
uint8_t g_buf[kBufBytes] __attribute__((aligned(64)));

}  // namespace

// hex print without division or printf number formatting
void put_hex(const char* tag, uint32_t v) {
  char s[9];
  for (int k = 0; k < 8; ++k) s[k] = "0123456789abcdef"[(v >> (28 - 4 * k)) & 15];
  s[8] = 0;
  printf("%s %s\n", tag, s);
}

void cpu_stress_run(void) {
  // 1. M extension, back to back and dependent
  g_seed = 0x12345678u;
  uint32_t acc = 1;
  uint32_t per_op[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < 200000; ++i) {
    const uint32_t a = pick_operand(), b = pick_operand();
    uint32_t r;
    const uint32_t sel = rnd() & 7;
    switch (sel) {
      case 0: r = op_mul(a, b); break;
      case 1: r = op_mulh(a, b); break;
      case 2: r = op_mulhsu(a, b); break;
      case 3: r = op_mulhu(a, b); break;
      case 4: r = op_div(a, b); break;
      case 5: r = op_divu(a, b); break;
      case 6: r = op_rem(a, b); break;
      default: r = op_mul(op_mulhu(a, b), op_mul(a, acc)); break;  // dependent chain
    }
    acc = acc * 31u + r;
    per_op[sel] = per_op[sel] * 31u + r;
    if (i == 0) put_hex("FIRST", r);
  }
  for (int k = 0; k < 8; ++k) {
    char tag[] = "OP0";
    tag[2] = (char)('0' + k);
    put_hex(tag, per_op[k]);
  }
  put_hex("STRESS_MUL", acc);
  printf("PRINTF_CHECK %08lx %lu\n", (unsigned long)0x71f14892u, (unsigned long)1911638162u);

  // 2. mixed-width stores and loads, immediate reuse, random lines
  volatile uint8_t* b8 = g_buf;
  for (uint32_t i = 0; i < kBufBytes; ++i) b8[i] = (uint8_t)i;
  g_seed = 0x9abcdef1u;
  uint32_t sum = 0;
  for (int i = 0; i < 400000; ++i) {
    const uint32_t r = rnd();
    const uint32_t off = (r >> 8) % kBufBytes;
    const uint32_t v = rnd();
    switch (r & 15) {
      case 0: b8[off] = (uint8_t)v; sum += b8[off]; break;
      case 1: *(volatile uint16_t*)(b8 + (off & ~1u)) = (uint16_t)v;
              sum += *(volatile int16_t*)(b8 + (off & ~1u)); break;
      case 2: *(volatile uint32_t*)(b8 + (off & ~3u)) = v;
              sum += *(volatile uint32_t*)(b8 + (off & ~3u)); break;
      case 3: *(volatile uint32_t*)(b8 + (off & ~3u)) = v;
              b8[(off & ~3u) + 1] = (uint8_t)(v >> 13);
              sum += *(volatile uint32_t*)(b8 + (off & ~3u)); break;
      case 4: sum += *(volatile int8_t*)(b8 + off); break;
      case 5: sum += *(volatile uint16_t*)(b8 + (off & ~1u)); break;
      case 6: { volatile uint32_t* p = (volatile uint32_t*)(b8 + (off & ~31u));
                for (int k = 0; k < 8; ++k) p[k] = v + k;            // whole line
                for (int k = 0; k < 8; ++k) sum += p[k] * (k + 1); } break;
      case 7: { const uint32_t o2 = (off + 32768u) % kBufBytes & ~3u;   // same set, other tag
                *(volatile uint32_t*)(b8 + (off & ~3u)) = v;
                *(volatile uint32_t*)(b8 + o2) = ~v;
                sum += *(volatile uint32_t*)(b8 + (off & ~3u)) ^ *(volatile uint32_t*)(b8 + o2); } break;
      default: sum += *(volatile uint32_t*)(b8 + (off & ~3u)); break;
    }
    sum = sum * 33u + (uint32_t)i;
  }
  uint32_t h = 2166136261u;
  for (uint32_t i = 0; i < kBufBytes; ++i) h = (h ^ b8[i]) * 16777619u;
  put_hex("STRESS_MEM_SUM", sum);
  put_hex("STRESS_MEM_HASH", h);

  // 3. control flow: recursion deeper than the 8-entry RAS, returns right after
  // calls, indirect calls through a table, data-dependent branches
  g_seed = 0x0badf00du;
  uint32_t cf = 0;
  for (int i = 0; i < 3000; ++i) {
    const uint32_t r = rnd();
    cf = cf * 31u + rec_mix(4 + (r & 15), r);
    cf = cf * 33u + kFns[(r >> 8) & 3](cf + (uint32_t)i);
  }
  put_hex("STRESS_CF_REC", cf);
  uint32_t br = 0;
  for (int i = 0; i < 400000; ++i) {
    const uint32_t r = rnd();
    if (r & 1) br += r >> 3;
    else br ^= r;
    if ((r & 6) == 2) br = br * 5u + 1u;
    switch ((r >> 4) & 7) {
      case 0: br += 3; break;
      case 1: br ^= 0x1234u; break;
      case 2: br = (br << 1) | (br >> 31); break;
      case 3: br -= r; break;
      case 4: br += kFns[r & 3](br); break;
      case 5: br *= 7u; break;
      case 6: br ^= br >> 7; break;
      default: br += i; break;
    }
  }
  put_hex("STRESS_CF_BR", br);
  printf("STRESS_DONE\n");
}

#if !defined(__riscv)
int main() { cpu_stress_run(); return 0; }
#endif

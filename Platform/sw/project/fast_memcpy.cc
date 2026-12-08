// =============================================================================
// fast_memcpy.cc -- word-copy memcpy for the RISC-V build
//
// newlib-nano's memcpy is size-optimized and copies one byte per iteration.
// TFLM uses memcpy for RESHAPE and other tensor copies (tens of KB each), so a
// word-wide version saves millions of cycles per inference. Being linked in
// from the application objects, this definition takes precedence over libc's.
// =============================================================================
#if defined(__riscv)
#include <stddef.h>
#include <stdint.h>

extern "C" __attribute__((optimize("no-tree-loop-distribute-patterns")))
void* memcpy(void* dst, const void* src, size_t n) {
  uint8_t* d = (uint8_t*)dst;
  const uint8_t* s = (const uint8_t*)src;
  if (n >= 16 && (((uintptr_t)d ^ (uintptr_t)s) & 3) == 0) {
    while ((uintptr_t)d & 3) {
      *d++ = *s++;
      --n;
    }
    uint32_t* dw = (uint32_t*)d;
    const uint32_t* sw = (const uint32_t*)s;
    while (n >= 32) {
      const uint32_t a0 = sw[0], a1 = sw[1], a2 = sw[2], a3 = sw[3];
      const uint32_t a4 = sw[4], a5 = sw[5], a6 = sw[6], a7 = sw[7];
      dw[0] = a0; dw[1] = a1; dw[2] = a2; dw[3] = a3;
      dw[4] = a4; dw[5] = a5; dw[6] = a6; dw[7] = a7;
      dw += 8;
      sw += 8;
      n -= 32;
    }
    while (n >= 4) {
      *dw++ = *sw++;
      n -= 4;
    }
    d = (uint8_t*)dw;
    s = (const uint8_t*)sw;
  }
  while (n--) *d++ = *s++;
  return dst;
}
#endif

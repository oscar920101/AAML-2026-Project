#include "proj_menu.h"

#include <stdint.h>
#include <stdio.h>

#include "menu.h"
#include "platform_config.h"
#include "platform_test.h"

namespace {

// Development helper: return to the boot ROM without reconfiguring the FPGA,
// so DDR keeps its contents and the host only re-uploads changed chunks.
// D-cache: fence.i writes back every dirty line; then reading a large unused
// region evicts all (now clean) lines so no stale data survives the upload.
void warm_reboot(void) {
  printf("WARM_REBOOT\n");
  for (volatile uint32_t i = 0; i < PLATFORM_REBOOT_DELAY_LOOPS; ++i) {
  }
#if defined(__riscv)
  __asm__ volatile("fence.i" ::: "memory");
  volatile const uint32_t* scratch = (volatile const uint32_t*)0x6E000000u;
  uint32_t sink = 0;
  for (uint32_t i = 0; i < (1u << 20) / 4; i += 8) sink += scratch[i];
  (void)sink;
  __asm__ volatile("fence.i" ::: "memory");
  __asm__ volatile("jr %0" ::"r"(0u));
#endif
}

#ifdef NPU_RDBENCH
#include "npu.h"
void rdbench(void) {
  static const int ks[] = {16, 32, 64, 256};
  static const int mos[] = {2, 4, 8, 16};
  static const int sts[] = {1, 2, 4, 8, 32, 65};
  for (int ki = 0; ki < 4; ++ki)
    for (int si = 0; si < 6; ++si) {
      printf("RD K=%d stride=%d :", ks[ki], ks[ki] * sts[si]);
      for (int mi = 0; mi < 4; ++mi) {
        const int n = 1024;
        NPU_REGW(30, 0, mos[mi]);
        NPU_REGW(0, 0x68000000u, ks[ki]);
        NPU_REGW(2, 0x64000000u, ks[ki] * sts[si]);
        NPU_REGW(4, 0x6D000000u, n);
        NPU_REGW(6, 0, 0);
        NPU_REGW(8, 1, ks[ki]);
        NPU_REGW(10, n, 0);
        NPU_REGW(12, 0, 1 << 30);
        NPU_REGW(14, 0, 0);
        NPU_REGW(16, -128, 127);
        NPU_START(1);
        uint32_t c = NPU_WAIT();
        printf(" mo%d %lu", mos[mi], (unsigned long)c);
      }
      printf("\n");
    }
  NPU_REGW(30, 0, 0);
  printf("RDBENCH_END\n");
}
#endif

const MenuItem kLabItems[] = {
#ifdef NPU_RDBENCH
    MENU_ITEM('b', "read bench", rdbench),
#endif
    MENU_ITEM('a', "Basic platform tests", platform_test),
    MENU_ITEM('r', "Warm reboot to boot ROM (dev)", warm_reboot),
    MENU_END,
};

const Menu kLabMenu = {
    "Final Project",
    "lab",
    kLabItems,
};

}  // namespace

void lab_menu_run(void) { menu_run(&kLabMenu); }

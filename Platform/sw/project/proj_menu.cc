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

const MenuItem kLabItems[] = {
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

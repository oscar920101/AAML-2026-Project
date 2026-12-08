# Optimization log

Each round lists: what was tried, the latency (5 samples, total cycles), clock,
WNS, result, and why it was kept or dropped. Baseline log from the course:
263.17 G cycles for 5 samples at 65 MHz.

| # | Date | Branch | Change | 5-sample cycles | Clock | WNS | Result |
|---|---|---|---|---|---|---|---|
| 0 | 2026-12-09 | main | GEMM + EWISE + ROWOP engines (see docs/NPU_DESIGN.md) | 234.8 M | 65 MHz | +0.049 ns (with modified build_SoC.tcl) | Not compliant: `build_SoC.tcl` must not be modified. Needs a timing fix. |

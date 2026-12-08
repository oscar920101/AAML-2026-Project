# Optimization log

Each round lists: what was tried, the latency (5 samples, total cycles), clock,
WNS, result, and why it was kept or dropped. Baseline log from the course:
263.17 G cycles for 5 samples at 65 MHz.

| # | Date | Branch | Change | 5-sample cycles | Clock | WNS | Result |
|---|---|---|---|---|---|---|---|
| 0 | 2026-12-09 | main | GEMM + EWISE + ROWOP engines (see docs/NPU_DESIGN.md) | 234.8 M | 65 MHz | +0.049 ns (with modified build_SoC.tcl) | Not compliant: `build_SoC.tcl` must not be modified. Needs a timing fix. |
| 1 | 2026-12-09 | exp/timing-cpu → main | Revert `build_SoC.tcl`. CPU register file written on posedge with WB→ID bypass (removes half-cycle paths). Profiler reports per-op NPU/cache cycles. | 234,776,081 (3611 ms) | 65 MHz | +0.342 ns | Kept: 5/5 PASS, compliant. Same cycles as round 0 (timing-only change). |

## Notes

- Round 1: the old worst path was regfile (negedge write) → `jalr` target
  adder, a half-cycle path. The new worst path is the CPU hazard/stall → instruction-queue
  CE (18 levels). A higher clock needs that path pipelined.

# Optimization log

Each round lists: what was tried, the latency (5 samples, total cycles), clock,
WNS, result, and why it was kept or dropped. Baseline log from the course:
263.17 G cycles for 5 samples at 65 MHz.

| # | Date | Branch | Change | 5-sample cycles | Clock | WNS | Result |
|---|---|---|---|---|---|---|---|
| 0 | 2026-12-09 | main | GEMM + EWISE + ROWOP engines (see docs/NPU_DESIGN.md) | 234.8 M | 65 MHz | +0.049 ns (with modified build_SoC.tcl) | Not compliant: `build_SoC.tcl` must not be modified. Needs a timing fix. |
| 1 | 2026-12-09 | exp/timing-cpu → main | Revert `build_SoC.tcl`. CPU register file written on posedge with WB→ID bypass (removes half-cycle paths). Profiler reports per-op NPU/cache cycles. | 234,776,081 (3611 ms) | 65 MHz | +0.342 ns | Kept: 5/5 PASS, compliant. Same cycles as round 0 (timing-only change). |

| 2 | 2026-12-09 | exp/lut-rsqrt-tanh → main | int8 RSQRT and TANH: 256-entry tables built in Prepare from the stock code. Profiler: summary covers the last sample only. | 224,756,747 (3457 ms) | 65 MHz | +0.342 ns (same bitstream) | Kept: 5/5 PASS, −4.3%. |

## Notes

- Round 1: the old worst path was regfile (negedge write) → `jalr` target
  adder, a half-cycle path. The new worst path is the CPU hazard/stall → instruction-queue
  CE (18 levels). A higher clock needs that path pipelined.
- Round 2, steady-state profile (sample 1, before the change, 46.5 M):
  NPU busy 33.2 M (FC 17.1, ADD 3.7, MUL 3.5, TRANSPOSE 2.7, BMM 1.5,
  RESHAPE 1.2, SOFTMAX 1.2), cache maintenance 7.7 M (about 18.5 K per op,
  mostly invalidating 64 KB outputs at about 9 cycles per line, since CBOs take the
  LSU/MMU slow path), CPU 5.5 M (RSQRT 1.7, MEAN 1.5, TANH 0.4, GATHER 0.3).
  Sample 0 is about 4 M slower than the others because it builds the NPU LUTs and softmax
  tables on first use.
- Round 2 pitfall: `RuntimeShape shape({256})` builds a 256-*dimension*
  shape in this TFLM version, so the TANH table was never filled. Use
  `RuntimeShape(1, &dim)`. The host simulation caught it, and `tanh.cc` now
  cross-checks the table against the reference under `HOST_SIM`.
- The host simulation needs a clean build (`rm -rf tools/host_sim/build`) after
  removing a patch file. Otherwise stale objects make it fail misleadingly.

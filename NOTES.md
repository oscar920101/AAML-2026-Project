# Optimization log

Each round lists: what was tried, the latency (5 samples, total cycles), clock,
WNS, result, and why it was kept or dropped. Baseline log from the course:
263.17 G cycles for 5 samples at 65 MHz.

| # | Date | Branch | Change | 5-sample cycles | Clock | WNS | Result |
|---|---|---|---|---|---|---|---|
| 0 | 2026-12-09 | main | GEMM + EWISE + ROWOP engines (see docs/NPU_DESIGN.md) | 234.8 M | 65 MHz | +0.049 ns (with modified build_SoC.tcl) | Not compliant: `build_SoC.tcl` must not be modified. Needs a timing fix. |
| 1 | 2026-12-09 | exp/timing-cpu → main | Revert `build_SoC.tcl`. CPU register file written on posedge with WB→ID bypass (removes half-cycle paths). Profiler reports per-op NPU/cache cycles. | 234,776,081 (3611 ms) | 65 MHz | +0.342 ns | Kept: 5/5 PASS, compliant. Same cycles as round 0 (timing-only change). |

| 2 | 2026-12-09 | exp/lut-rsqrt-tanh → main | int8 RSQRT and TANH: 256-entry tables built in Prepare from the stock code. Profiler: summary covers the last sample only. | 224,756,747 (3457 ms) | 65 MHz | +0.342 ns (same bitstream) | Kept: 5/5 PASS, −4.3%. |
| 3 | 2026-12-09 | exp/hw-coherence → main | Hardware coherence: the NPU writer invalidates each D-cache line before writing it, through a new non-AXI port (NPU → CPU → `dcache_pro` `COH` state). Software no longer invalidates outputs. | 186,481,696 (2868 ms) | 65 MHz | +0.133 ns | Kept: 5/5 PASS, −17.0%. |
| 4a | 2026-12-09 | exp/prepare-luts | EWISE / softmax / row-sum LUTs built in the kernels' Prepare instead of on first use. | 187,080,640 | 65 MHz | +0.133 ns (same bitstream) | Not merged alone: sample 0 −3 M, but samples 1–4 +0.9 M each (code-layout effect, see notes). |
| 4b | 2026-12-09 | exp/prepare-luts → main | 4a + linker.ld: hot Invoke code grouped at the start of `.text`; `.rodata` and `.bss` (tensor arena first) at fixed addresses. | 182,696,280 (2810 ms) | 65 MHz | +0.133 ns (same bitstream) | Kept: 5/5 PASS, −2.0%. Earlier runs gave 182.75 M, and 182.73 M / 182.72 M with code shifted by 0x20 / 0x40. |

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
- Round 3 (hardware coherence; the user chose this option):
  - **Protocol.** `npu_axi_wr` keeps a pointer `ivp` ahead of the AW pointer.
    It issues no AW until the first and last 32 B line of a queued segment
    have been invalidated. It remembers the last invalidated line, so a
    burst over one line costs one request.
  - **When requests go out.** Requests leave the NPU only while the CPU is
    stalled in WAIT (`wait_pend`). `Backend_top` also gates them with
    `~mem_busy`, and `dcache_pro` takes `COH` only from IDLE when no CPU
    request is pending. The CPU therefore never sees the cache busy, which
    matters because `dcache_rdy_o` is unconnected.
  - **Software side.** Software still cleans the partial edge lines of
    contiguous outputs and the whole span of strided outputs, because
    invalidating drops dirty bytes the NPU does not overwrite. It does no
    invalidation, neither before nor after the op. `-DNPU_SW_COHERENCE`
    restores the old software scheme for older bitstreams.
  - **Testbench.** `tools/hw_sim/tb_npu.v` models the port with a random
    ack delay and errors on any AW to a line that was not invalidated:
    24/24 pass with STALL 1 and 0.
  - **Bug found in the testbench.** A segment spanning two lines bounced
    between first-line and last-line requests forever. Fixed with the
    `iv_half` flag.
  - **Block design and tooling.** The block design was edited once with
    `update_module_reference` + `connect_bd_net`; `build_SoC.tcl` is
    untouched. The `.xci` `value_permission` changes came from Vivado (see
    README).
  - **Cost.** WNS dropped from +0.342 to +0.133 ns, and the worst path is
    still in the CPU. Sample 0 is still about 4 M slower (first-use LUTs).
  - **Board.** The first board run failed with "no current hw_target":
    WSL had lost the USB attach. Re-run `usbipd attach --wsl --busid 4-7`.
- Round 4: the layout investigation, all on the board with the round-3
  bitstream.
  - **Board noise is small.** Re-running the same binary moves the total by
    about 0.1 M.
  - **4a's slowdown is layout, not logic.** A runtime flag that switches the
    Prepare-time builds off, with byte-identical `.text`, gives the same
    steady state (37.02 M either way). Sample 0 drops from 41.07 M to 37.11 M.
    So the build in Prepare has no steady-state cost.
  - **Tensor arena address: ±0.25 M per sample.** The arena moves whenever
    `.rodata` grows. It is now fixed at 0x62C80000.
  - **Code position.** Shifting all of `.text` by 0x20 flipped the
    per-sample total between about 37.1 M and 37.35 M (bimodal). The profile
    showed the difference was NPU-busy time of EWISE ops only (TRANSPOSE
    +150 K, MUL +70 K), not GEMM or ROWOP. Likely cause: instruction fetches
    during WAIT competing with memory-bound NPU traffic.
  - **Relative layout.** Main happened to sit in a better state, about
    36.45 M per sample, which 4a's code changes lost.
  - **Fix.** Group the per-node hot code (driver, interpreter loop, the
    kernels this model uses) at the start of `.text`. That gives about
    36.5 M per sample, unchanged by 0x20 / 0x40 shifts.
  - **Next idea.** The hot block is still about 70 KB, because each kernel
    Eval inlines its reference fallback. Moving fallbacks into separate cold
    functions could shrink it below the 16 KB I-cache.
  - **Tools.** gprof on the host sim (difference of 3-sample and 1-sample
    runs) gave the list of functions called during Invoke.
- The host simulation needs a clean build (`rm -rf tools/host_sim/build`) after
  removing a patch file. Otherwise stale objects make it fail misleadingly.

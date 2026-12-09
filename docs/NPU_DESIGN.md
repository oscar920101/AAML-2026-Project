# BERT-Medium NPU — design and handoff notes

How the accelerator works, how to build and test it, and where the remaining
time goes. Cycle counts are for one inference (`public_test_0`) on the Arty
A7-100T (65 MHz up to the last row, then 70 MHz). All results are bit-exact
with the golden outputs.

| Version | Cycles / inference | What changed |
|---|---|---|
| Baseline (stock software) | 52.7 G | – |
| GEMM engine | 2.05 G | FULLY_CONNECTED, BATCH_MATMUL on the NPU |
| + EWISE engine | 156 M | ADD / SUB / MUL / SQUARED_DIFFERENCE on the NPU |
| + cache tracking, NPU transpose | 136 M | fewer D-cache clean/invalidate passes |
| + ROWOP engine | 59 M | SOFTMAX and MEAN row sums on the NPU |
| + fixed-point MEAN tail | 50.8 M | no soft-float in MEAN |
| + Prepare-time RSQRT/TANH tables | 48.1 M | |
| + hardware cache coherence | 40.5 M | NPU invalidates the D-cache lines it writes |
| + all LUTs built in Prepare, hot code grouped by the linker | 36.6 M | sample 0 no longer pays for table builds |
| + 70 MHz (CPU timing fixes) | **36.2 M** | 7.7% shorter period |

Full grading-style run (`make run`, 8,000,000-byte arena, unmodified
`build_SoC.tcl`, WNS +0.234 ns at 70 MHz):

| Samples | Result | Cycles |
|---|---|---|
| 0–4 | all PASS | 36.2 M, 36.1 M, 36.1 M, 36.2 M, 36.3 M |
| Total | 5 / 5 PASS | **181.0 M** (2.585 s) |

Per-round history, including failed attempts, is in [`NOTES.md`](../NOTES.md).
The rules for which files may change are in [`CLAUDE.md`](../CLAUDE.md).

The course's baseline log is 263.17 G cycles for 5 samples at 65 MHz
(about 4,049 s), so this is about 1,570x faster in wall-clock time.

## 1. Overview

```
 CPU (rv32im) --CUSTOM-0--> NPU.v : 32 config regs, START / WAIT / STATUS
                              |
             +----------------+----------------+
             |                |                |
         npu_gemm         npu_ewise        npu_rowop        (one runs at a time)
             |                |                |
             +---- npu_axi_rd (reads, tagged) -+--> AXI4 master --> DDR3
             +---- npu_axi_wr (byte segments) -+
```

* Command interface (`funct3`): `0 REGW` writes `reg[f7]=rs1, reg[f7+1]=rs2`;
  `1 START` launches op `f7` (1 GEMM, 2 EWISE, 3 ROWOP) and returns at once;
  `2 WAIT` blocks until the op finishes and returns its cycle count;
  `3 STATUS` returns the busy bit.
* The NPU reads and writes DDR directly. It invalidates the D-cache lines it
  writes through a dedicated non-AXI port, and the driver cleans the lines
  the NPU reads (Section 4).
* The register map and the exact arithmetic of every op are documented in
  [`Platform/sw/project/npu.h`](../Platform/sw/project/npu.h). That header is
  the specification; the RTL, the C model and the testbench all follow it.

## 2. Hardware (`Platform/hw/srcs/`)

| File | Role |
|---|---|
| `NPU.v` | Top: register file, command decode, engine muxing, AXI reader and writer |
| `npu_gemm.v` | int8 GEMM, 25 x 8 DSP MAC array, bias, requantization |
| `npu_ewise.v` | Element-wise ops via two 256-entry int32 LUTs, 2 elements/cycle |
| `npu_rowop.v` | Per-row SOFTMAX (max, exp-sum, reciprocal, scale) and ROWSUM |
| `npu_requant.v` | Bit-exact TFLM `MultiplyByQuantizedMultiplier` + zero point + clamp (9 stages) |
| `npu_axi_rd.v` | Read requests {addr, len, tag} → AXI bursts (≤256 beats, no 4 KB crossing); unaligned starts are re-packed |
| `npu_axi_wr.v` | Byte segments {addr, ≤8 bytes} → AXI writes with strobes; asks the D-cache to invalidate each line before writing it |
| `npu_ram.v` | BRAM wrappers, X bank (2048+512 words), DSP MAC cell |

### GEMM (op 1)
`Y = clamp(MBQM(sum_k (X+x_off)(W+w_off) + bias) + zp)`, with W either
`[N][K]` or transposed `[K][N]`.
* Each of the 25 rows holds one token's X in its own bank. W streams down the
  rows in groups of 8 output channels with systolic skew. Each row has 8 MACs,
  so 200 MACs per cycle.
* Normal W is double-buffered per group; transposed W is loaded once.
* Limits: M ≤ 125, 25 ≤ K ≤ 2048, N ≤ 4096.

### EWISE (op 2)
`v = LA[a] op LB[b]` (ADD, MUL, or SQD = `(LA+LB)^2`), followed by requant.
* TFLM's int8 ADD/SUB/MUL/SQUARED_DIFFERENCE do per-input rescaling. That part
  only depends on the int8 value, so the driver tabulates it into the two LUTs.
  SUB is ADD with LB negated.
* Supports a per-input row stride and column broadcast.
* The same op doubles as a strided copy engine for RESHAPE and TRANSPOSE.

### ROWOP (op 3)
* SOFTMAX reproduces TFLM's int8 softmax exactly. The CPU builds two tables
  per softmax parameter set: `exp(-d)` and the same value rescaled to Q12.
  - The hardware computes the row max while loading the row.
  - It then sums the table entries, 4 per cycle.
  - It runs gemmlowp's Newton-Raphson reciprocal, about 45 cycles, on a shared
    32x32 multiplier.
  - It writes 2 outputs per cycle.
  - Rows must have ≤ 511 elements so the sum stays below 2^28.
* ROWSUM writes one int32 sum per row. MEAN uses it; its float tail stays on
  the CPU.

### Resources and timing (post-route, 70 MHz)
* The NPU uses 13.1 K LUT, 11.2 K FF, 65 RAMB36, 25 RAMB18 and 226 of the
  240 DSPs.
* WNS is +0.234 ns at 70 MHz with the course's unmodified `build_SoC.tcl`
  (which must not be changed). At 65 MHz it was +0.133 ns.
* Fixes that made 70 MHz fit:
  - NPU: `max_fanout` on the GEMM row-capture enable and X-bank write port;
    `NW - 1` precomputed in ROWOP; EWISE LUT writes registered.
  - CPU: the instruction queue accepts on `~full` only; the D-cache fast-path
    test is registered; the RAS term is ORed into `redirect_valid_o` without
    passing through `redirect_flush` again (README lists the details).
  - Remaining worst paths at 70 MHz: EX operand forwarding → branch compare
    → redirect → I-cache/fetch enables, and EX/MEM → D-cache tag lookup →
    data BRAM write enable. 75 MHz needs about 0.95 ns more.
* The provided CPU's register file used to be written on the falling edge, so
  regfile → ID logic (e.g. the speculative `jalr` target adder) was a
  half-cycle path and the SoC's worst path (−0.002 ns with the NPU added).
  [`Register.v`](../Platform/hw/srcs/sources_1/imports/Register.v) now writes
  on the rising edge with a WB → ID write-through bypass, which keeps the
  same behavior and makes these full-cycle paths.

## 3. Software (`Platform/sw/project/`, `Platform/sw/tflm_patches/`)

| TFLM op | Path |
|---|---|
| FULLY_CONNECTED, BATCH_MATMUL | `npu_gemm()` from the patched reference headers `fully_connected.h`, `batch_matmul.h` |
| ADD, SUB, MUL, SQUARED_DIFFERENCE | `npu_binary_int8()` (`npu_tflm.cc`): builds the LUTs and folds broadcasts into 2-D; CPU fallback if unsupported |
| TRANSPOSE | `npu_transpose_rows_int8()`: strided copies on EWISE |
| RESHAPE | `npu_copy_bytes()` for ≥ 8 KB; `memcpy` otherwise |
| SOFTMAX | `fast_softmax_int8()` → ROWOP; table-driven CPU code as fallback |
| MEAN (last axis) | `fast_row_sums_int8()` → ROWSUM, then `fast_mean_tail_int8()` |
| RSQRT, TANH (int8) | 256-entry table built in Prepare from the stock code (`elementwise.cc`, `tanh.cc`) |
| everything else | stock TFLM |

* `fast_mean_tail_int8()` replaces the float tail
  `round(sum/inner*scale+bias)`. It computes the value in 64-bit fixed point
  and only runs the float expression when the value lies within a proven
  error bound of a rounding boundary. The host simulation checks every row
  against the float code.
* `fast_memcpy.cc` replaces `memcpy` with word copies.
* `op_profiler.cc` prints per-op cycles, with the NPU-busy and
  cache-maintenance parts, when built with `-DOP_PROFILE`.
  `-DOP_PROFILE_TRACE` adds one line per node.
  `-DMODEL_SAMPLE_LIMIT=n` runs only the first n samples.
* Kill switches for A/B testing: `-DNPU_DISABLE_EWISE`, `-DNPU_DISABLE_ROWOP`.

**Rule:** every modified TFLM file must live under `tflm_patches/`. The build
copies it over the TFLM tree.

## 4. Cache coherence (important when adding kernels)

The NPU sees DDR, while the CPU may hold dirty lines.

**Hardware part (writes).**
* Before `npu_axi_wr` sends the AW for a 32-byte line, it sends that line's
  address on `coh_req_o/coh_line_o`. The path is NPU → `CPU.v` →
  `Backend_top.v` → `dcache_pro.v`.
* The D-cache invalidates the line in a one-cycle `COH` state and acks. Any
  dirty copy is dropped.
* Requests go out only while the CPU is stalled in WAIT, and only when the
  MEM stage is idle (`~mem_busy`). `COH` is entered only from IDLE with no
  CPU request pending, so the CPU never sees a busy cache. This matters
  because the cache's ready output is not used by the pipeline.
* The block design wires this with three extra non-AXI nets.

**Software part, in [`npu.cc`](../Platform/sw/project/npu.cc):**
* **Inputs:** cleaned before an op, unless the range is *known clean*. A range
  is known clean if it was cleaned or written by the NPU since the last CPU
  kernel ran. Known-clean ranges are tagged with `g_npu_cpu_epoch`.
* **Outputs:** only the lines the NPU does not overwrite completely are
  cleaned (written back) before the op. Their other bytes may hold dirty CPU
  data, which the hardware invalidate would otherwise drop.
  - Contiguous outputs: only the two partial lines at the edges.
  - Strided outputs: the whole span.
  
  Nothing is needed after the op.
* `-DNPU_SW_COHERENCE` restores the old software-only scheme, for a bitstream
  without the coherence port:
  - Invalidate contiguous outputs before the op.
  - Invalidate strided outputs after the op.
* **Epoch:** the interpreter calls `npu_note_node_done()` after every node
  (patched `micro_graph.cc`). It bumps the epoch unless the node only used
  the NPU.

When a kernel calls the NPU and then stores into tensor memory with the CPU
(MEAN does), it must set `g_npu_node_npu_only = false` afterwards. Otherwise
stale known-clean records survive and a later NPU op can read stale DDR.

## 5. Build, test, run

Arena size: stock TFLM needs ≥ 961,312 bytes for this model. The Makefile
default (262,144) is too small. Development used 2 MB; the course's sample
log uses 8,000,000. Set it in `Platform/sw/project.mk`:

```
TENSOR_ARENA_SIZE := 8000000
APP_DEFINES += -DOP_PROFILE -DMODEL_SAMPLE_LIMIT=1   # optional
```

`Platform/sw/runtime/linker.ld` also places `.sdata/.sbss/.srodata` inside
the zeroed `.data/.bss` sections. Before that fix, small static variables
started with garbage.

**Code and data layout matter (about 2%).** The CPU has a 16 KB 2-way
I-cache, and the per-node code was spread over about 70 KB. An unrelated
code change could therefore move the 5-sample total by ±1%. Code placement
even changed the NPU time of memory-bound EWISE ops. `linker.ld` now handles
this:
- It puts the hot code (NPU driver, interpreter loop, the kernels this model
  uses) first in `.text`.
- It puts `.rodata` and `.bss` (tensor arena first) at fixed addresses.

If you add a kernel that runs per node, add its object file to the hot list.
To compare two versions, look at the steady-state samples (1–4). A board
re-run of the same binary varies by only about 0.1 M.

Every table (EWISE LUTs, softmax exp tables, row-sum table) is built in the
kernels' Prepare (`npu_binary_prewarm`, `fast_softmax_prewarm`,
`fast_row_sums_prewarm`). The host simulation prints how many tables were
built during Invoke, and that number should be 0.

| Flow | Command | Time |
|---|---|---|
| RTL testbench (24 cases, random AXI stalls) | `tools/hw_sim/run.sh [STALL=1]` — needs Vivado on PATH and a prior `make sw_build` (for gemmlowp headers) | ~15 s |
| Host simulation (C model of the NPU, 5 samples) | `cd tools/host_sim && make -j16 && ./build/host_sim 5` | ~10 s |
| Bitstream | `make prog` (or the Vivado batch flow in `Platform/hw/build_SoC.tcl`) | ~13 min |
| Board, unattended | `tools/board/run_board.py --bin Platform/build/sw/main.bin --bit Platform/build/out.bit --keys t --until "Total for"` | ~10 min (upload) |

When you change the RTL, add a case to `tools/hw_sim/gen_tests.cc`. When you
change an op's semantics, update the C model in
`tools/host_sim/npu_model.cc` and `npu.h` too.

## 6. Where the time goes now (50.8 M cycles)

| Op | Cycles | Notes / ideas |
|---|---|---|
| FULLY_CONNECTED | 18.9 M | About 83% of the 200 MAC/cycle peak; compute-bound. More speed needs a higher clock or packing two int8 MACs per DSP. |
| ADD | 7.5 M | EWISE reads A and B through one 32-bit port. Keep a broadcast row resident instead of re-reading it, and overlap reads and writes better. |
| npu_cache (all ops) | 7.7 M before hardware coherence; most of it is gone now (re-profile) | Remaining input cleans. Track more producer→consumer pairs as known clean. |
| MUL | 6.1 M | Same as ADD. LayerNorm's gamma/beta are broadcast rows. |
| TRANSPOSE | 3.4 M | Could be fused into the GEMM X/W loaders (strided reads). |
| MEAN, SUB, SQD, RSQRT, RESHAPE, BMM, SOFTMAX | 1.5–2.3 M each | LayerNorm is MEAN, SQD, MEAN, ADD, RSQRT, MUL, SUB… and could become one fused NPU op. |

* **Clock:** allowed in 5 MHz steps via `PLATFORM_CLOCK_HZ` in
  `Platform/sw/app/platform_config.h`. Slack must stay ≥ 0, and the CPU's
  half-cycle paths are the limit.

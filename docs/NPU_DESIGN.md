# BERT-Medium NPU — design and handoff notes

How the accelerator works, how to build and test it, and where the remaining
time goes. New to the project? Start with [`HANDOFF.md`](HANDOFF.md). Cycle counts are for one inference (`public_test_0`) on the Arty
A7-100T (65 MHz at first; the clock changes are rows of the table, now 105 MHz). All results are
bit-exact with the golden outputs.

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
| + 70 MHz (CPU timing fixes) | 36.2 M | 7.7% shorter period |
| + model rewrite: RESHAPE / TRANSPOSE folded | 31.5 M | no copies around the attention BMMs (section 3) |
| + CPU kernels declare their stores (cache tracking) | 31.0 M | no re-clean of LayerNorm inputs |
| + score chain fused (`AAML_ATTN_PRE`), last layer on the [CLS] row only | 28.1 M | section 3, passes 3–4 |
| + MEAN tail as a Prepare-time threshold table | 27.0 M | no soft-float in MEAN at all |
| + MEAN tail as a direct byte table | 26.6 M | one load per row |
| + embedding GATHER as NPU row copies | 26.4 M | no CPU cache misses on the 64 KB copy |
| + uniform attention (`AAML_UNIFORM_ATTN`, 6 of 8 layers) | 20.6 M | no Q/K projections, Q·Kᵀ or full softmax there (section 3) |
| + 75 MHz (CPU and ROWOP timing fixes) | 21.1 M | 6.7% shorter period; DDR latency costs more cycles |
| + 80 MHz (reset trees, CPU timing fixes) | 21.3 M | 6.3% shorter period |
| + fused LayerNorm (`AAML_LAYER_NORM`) | 20.6 M | ten ops → one per LayerNorm (section 3) |
| + NPU write bursts per 32-byte line | 19.9 M | element-wise outputs no longer one AXI burst per 8 bytes |
| + LayerNorm row sharing (EWISE B row table) | 19.1 M | `r·γ`, `m·r·γ`, `β − m·r·γ` once per distinct row value |
| + LayerNorm dedup tables kept between calls | 19.0 M | no per-call clear, tables stay cached |
| + 85 MHz (D-cache index, no back-to-back memory admission) | 19.2 M | 5.9% shorter period, +0.5% cycles |
| + 90 MHz (D-cache bypass enable, dedicated branch-target adder) | 19.2 M | 5.6% shorter period |
| + 95 MHz (two-stage multiplier, delayed D-cache store write) | 19.3 M | 5.3% shorter period, +0.24% cycles |
| + 100 MHz (registered EX redirect, two-cycle wrong-path squash) | 19.4 M | 5.0% shorter period, +0.48% cycles |
| + 4-lane EWISE | 19.1 M | broadcast-input passes (LayerNorm `x − m`, attention pre-chain, GATHER copies) at 4 elements/cycle |
| + two GEMM channels per DSP | 13.4 M | every FULLY_CONNECTED at 400 MACs/cycle (DSP pre-adder packing, section 2) |
| + EWISE row sums | 12.9 M | LayerNorm's squared differences summed on the fly, never written (section 2) |
| + D-cache cleared at reset; 95 MHz | 12.9 M | repeated `make run` safe; 5% longer period for timing margin |
| + residual ADD folded into LayerNorm (model rewrite pass 6) | 12.5 M | the ADD writes x and its row sums in one EWISE pass; no separate x row-sum pass (section 3) |
| + software overhead, softmax folded into ATTN_PRE (ROWOP input remap), stride-0 EWISE rows loaded once | 11.7 M | rounds 31–34 |
| + fused LayerNorm first steps (EWISE `LN_FUSE`), B row reuse | 11.2 M | ADD, m and the SQD row sums in one launch; a repeated B row is not reloaded (rounds 35–37) |
| + chained LayerNorm last steps (EWISE `CHAIN`), D-cache timing rewrite | 10.8 M | `x·rg` and `xs + t` in one launch, xs on chip (round 38) |
| + GEMM `X_KEEP` (Q/K/V FCs adjacent, model pass 10), `β − m·rg` as one chain (`C_ONCE`), faster dedup | 10.6 M | X loaded once for the three projections; ms on chip (round 39) |
| + LayerNorm output also written into the GEMM X banks (EWISE `X_BANK`) | 10.4 M | the FC after each LayerNorm (Q, V, FFN 1) skips reading X (round 41) |
| + FFN 1 output also written into the X banks (GEMM `Y_XBANK`, new region B) | 9.9 M | FFN 2 skips reading its 256 KB X: 401 K → 337 K cycles each, 7 per inference (round 45) |
| + LayerNorm row dedup in the NPU (EWISE `LN_DEDUP`) | 9.6 M | the fused first launch also numbers the distinct r and (m, r) and writes the row tables; no CPU dedup (round 47, 507 ms) |
| + ROWOP two rows overlapped (front FSM sums row r + 1 while the back FSM does RECIP and OUT of row r) | 9.5 M | about 111 instead of 145 cycles per 125-wide softmax row; ATTN_PRE 296 K → 228 K cycles (round 48, 504 ms) |
| + HEAD_BMM: W first and X under the compute, Y written back as whole lines (GEMM `P_OUTER`) | 9.5 M | HEAD_BMM 445 K → 358 K cycles per inference (round 49, 499 ms) |
| + CPU/NPU timing to 105 MHz, CPU/NPU overlap (deferred NPU wait), ROWOP RECIP under OUT, early D-cache invalidation | 9.2 M | rounds 50–63 on branch exp/105mhz, merged 2026-12-19 (437 ms) |
| + streaming LayerNorm engine, sparse FFN 2, `AAML_SELF_ATTN`, reference rows, 128-byte write bursts | 6.0 M | `npu_ln.v` replaces the EWISE engine; columns and heads that add nothing are skipped (round 64, 285 ms) |
| + GEMM outputs that only the NPU reads stay out of memory (`NO_Y`), write bursts up to 512 bytes | 5.7 M | fewer writes between the weight reads (round 66, 272 ms) |

Full board run of this version (17,000,000-byte arena, unmodified
`build_SoC.tcl`, **105 MHz**, WNS +0.136 ns / WHS +0.005 ns, built from a
fresh clone with `tools/hw_build_only.sh`; round 66). Round 63 took 45.9 M
cycles (437 ms, 105 MHz, WNS +0.075 ns). The round 49 version ran at 95 MHz
(47.4 M cycles, 0.499 s, WNS +0.119 ns), kept for timing margin until the
CPU timing fixes of rounds 50–57.

| Samples | Result | Cycles |
|---|---|---|
| 0–4 | all PASS | 5.58 M, 5.35 M, 5.64 M, 5.84 M, 6.21 M |
| Total | 5 / 5 PASS | **28.6 M** (0.272 s at 105 MHz) |

The time now depends on the input (skipped columns and heads), so samples
differ by up to 16%.

Per-round history, including failed attempts, is in [`NOTES.md`](../NOTES.md).
The rules for which files may change are in [`CLAUDE.md`](../CLAUDE.md).

The course's baseline log is 263.17 G cycles for 5 samples at 65 MHz
(about 4,049 s), so this is about 14,900x faster in wall-clock time.

## 1. Overview

```
 CPU (rv32im) --CUSTOM-0--> NPU.v : 32 config regs, START / WAIT / STATUS
                              |
             +----------------+----------------+
             |                |                |
         npu_gemm          npu_ln          npu_rowop        (one runs at a time)
             |                |                |
             +---- npu_axi_rd (reads, tagged) -+--> AXI4 master --> DDR3
             +---- npu_axi_wr (byte segments) -+
```

* Command interface (`funct3`): `0 REGW` writes `reg[f7]=rs1, reg[f7+1]=rs2`;
  `1 START` launches op `f7` (1 GEMM, 2 LN, 3 ROWOP) and returns at once;
  `2 WAIT` blocks until the op finishes and returns its cycle count;
  `3 STATUS` returns the busy bit and the smallest / largest int8 of the last
  GEMM's Y.
  On branch `exp/105mhz` (105 MHz timing) the NPU registers each command
  once before it writes a register or starts an engine. START still
  answers (`NPU_done`) in the same cycle; REGW and STATUS answer one cycle
  later. REGW returns `rs1 + rs2 + funct7` (the course stub's scalar
  compute, checked by lab menu test `a`); the driver ignores it.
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
| `npu_gemm.v` | int8 GEMM, 25 x 8 DSP array (two channels per DSP for FULLY_CONNECTED), bias, requantization |
| `npu_ln.v` | A whole int8 LayerNorm with its residual ADD in one pass, 4 elements/cycle; row copies |
| `npu_sparse.v` | Notes which X columns are at their zero point (or equal the reference row) in a whole pass; run list and column scanner for the GEMM |
| `npu_rowop.v` | Per-row SOFTMAX (max, exp-sum, reciprocal, scale) and ROWSUM, optional 256-byte input remap |
| `npu_requant.v` | Bit-exact TFLM `MultiplyByQuantizedMultiplier` + zero point + clamp (9 stages) |
| `npu_axi_rd.v` | Read requests {addr, len, tag} → AXI bursts (≤256 beats, no 4 KB crossing); unaligned starts are re-packed |
| `npu_axi_wr.v` | Byte segments {addr, ≤8 bytes} → AXI writes with strobes. Consecutive segments of one 32-byte line are merged into one entry (flushed when the line is full, the next segment does not continue it, or after 15 idle cycles); whole lines that follow each other go out as one burst of up to 16 lines, ending at a 512-byte boundary (`reg[31][6:5]`: 0 = 512, 1 = 128, 2 = 256 bytes). The FIFO holds 32 lines; `seg_space` tells the engines about at most 8 free ones. Asks the D-cache to invalidate each line before writing it |
| `npu_ram.v` | BRAM wrappers, X bank (region A 2048+512 words, region B 1024 words), GEMM DSP cell (`npu_mac2`, a DSP48E1 instance) |

### GEMM (op 1)
`Y = clamp(MBQM(sum_k (X+x_off)(W+w_off) + bias) + zp)`, with W either
`[N][K]` or transposed `[K][N]`.
* Each of the 25 rows holds one token's X in its own bank. W streams down the
  rows in groups with systolic skew. Each row has 8 DSPs.
* **Packed mode** (`w_off == 0`, W not transposed: every FULLY_CONNECTED):
  a group is 16 channels and DSP j gets two weights, `lo = W(16g+2j, k)` and
  `hi = W(16g+2j+1, k)`. Its pre-adder forms `hi·2^16 + lo`, so the
  accumulator holds `p = HI·2^16 + LO`. 400 MACs per cycle.
  - `|lo·x| ≤ 128·255 < 2^15`. When the low 16-bit field wraps, bit 15
    goes 1 → 0 for a positive product (carry) or 0 → 1 for a negative one
    (borrow); a product that does not wrap cannot move bit 15 that way. So a
    12-bit counter `c` per DSP, fed by bit 15 before / after each update and
    the product's sign (`sign(lo) ^ sign(x)`), counts the net carries, and
    exactly `LO = c·2^16 + p[15:0]`, `HI = p[43:16] − c`. The drain computes
    both (one subtract) before requantization.
  - Synthesis did not use the DSP's own pre-adder for behavioral code (it
    took a second DSP and spilled the rest of the multipliers into ~24 K
    LUTs), so `npu_mac2` instantiates `DSP48E1` (AD, B, M, P registers;
    OPMODE picks load or accumulate). The testbench links `unisims_ver`.
* **Plain mode** (other GEMMs: attention BMMs with a nonzero `w_off`,
  transposed W): `hi = 0`, one channel per DSP, 8 per group, 200 MACs per
  cycle, as before. Channel c of a group sits in W bank 2c.
* Normal W is double-buffered per group (16 banks); transposed W is loaded
  once.
* X bank regions: each of the 25 X banks has region A (words 0..2559,
  2048 + 512 words; X loads go here) and region B (words 3072..4095, one
  RAMB36; written by the LN engine and by Y_XBANK_B). An M×K X takes ceil(M/25)·ceil(K/4)
  words of a region. The three RAMs' output latches are reset to 0 when a
  read selects another RAM (the block RAM's own synchronous reset), so the
  read word is their OR: no wider mux than the old 2 to 1 (X bank → `xv`
  stayed at +0.70 ns).
* P_OUTER (flag 32, round 49; plain mode without bias or X_KEEP, N ≤ 128;
  the driver sets it in `npu_gemm_launch`, i.e. for HEAD_BMM, when also
  ceil(N/8)·ceil(K/4) ≤ 1024). Without it the tile order is group-outer, so
  a row of Y is only complete after the last group, every segment is its
  own short burst (Q·Kᵀ: 8 bytes at y + 125·t + 8g, not aligned, about
  6.2 cycles each on the board) and the first tile needs all of X. With it:
  W is requested first and kept whole (group g at g·KW, as in trans mode),
  then X; tile (p, g) runs in pass-outer order once W and X pass p are in,
  so X passes 1–4 load under the compute. The requantized segments go into
  a pass buffer (the two bias banks as 1024 × 64 bit, entry {p[0], r, g},
  two passes; a pass's half is reused once the emitter has read the pass
  two before), and an emitter reads each row back in (t, g) order once its
  last group is in, two cycles per piece. A packer re-cuts the bytes into
  aligned 8-byte segments (partial ones only where the byte stream breaks),
  which the writer merges into whole 32-byte lines. Y is the same bytes as
  without the flag. Board, per launch: Q·Kᵀ 15.5 K → about 11 K, P·V
  12.1 K → about 8.5 K cycles (HEAD_BMM 445 K → 358 K per inference).
* X_KEEP (flag 4): X is not read; the X banks still hold the X of the last
  GEMM that read it, the y of the last LN launch with `Y_BANK` (see
  below) or the Y of a GEMM with `Y_XBANK`, which must have had the same M
  and K. X_REGB (flag 8, with X_KEEP): X from region B.
* Y_XBANK (flag 16, with X_REGB, packed mode): each output segment also goes
  into region A, row t in bank t % 25 at (t / 25)·ceil(N/4) + 4g + 2h (h =
  the row's first or second segment of group g), one word per cycle; the
  second word only if the segment has more than 4 bytes, so no N writes
  past its slot. The X bank write port is free then (X_KEEP: no X load;
  the LN engine only writes while the GEMM is idle). The driver sets it for an FC
  whose X comes from region B when ceil(M/25)·ceil(N/4) ≤ 2560, and then
  records Y as region A's X (M = M, K = N): FFN 2 uses X_KEEP on it. Q / K /
  V also get it (their Y is not reused, but it costs nothing). The driver sets it when that GEMM had the same X address, row
  stride, M and K and nothing that may have written memory ran since (a CPU
  kernel, a declared CPU store, an LN / ROWOP launch, a raw GEMM launch,
  or a GEMM whose output overlaps its X). Used by the Q / K / V projections
  of the two non-uniform layers (model rewrite pass 10). Saves the X load
  (about 18 K cycles for 125×512).
* Board (100 MHz, cycles): 125×512×512 181.9 K → 101.1 K, 125×2048×512
  724 K → 401 K, 125×512×2048 675 K → 348 K. M = 1 is bound by the W
  stream (3.9 B/cycle) and unchanged.
* Limits: M ≤ 125, 25 ≤ K ≤ 2048, N ≤ 2048 (bias banks 1024 words each since
  round 43; the model's largest N is 2048).

* Y_XBANK_B (flag 128, without X_REGB): Y also goes into region B, where the
  LN engine reads it. Set for the FC in front of a LayerNorm (attention
  output, FFN 2).
* STATUS after a GEMM holds the smallest and largest Y it wrote (not for
  ACC_BIAS). `AAML_SELF_ATTN` uses it to find uniform heads.
* **SPARSE** (flag 64, with X_KEEP on a region A that a Y_XBANK GEMM wrote):
  FFN 1's activation puts most of its outputs on the zero point.
  `npu_sparse.v` watches Y_XBANK's writes and keeps one bit per (column k,
  pass p of 25 rows): some value differs from the zero point. FFN 2 then
  issues only the k set for its pass (a skipped k would add `0 * w`), and
  loads only the W columns that some pass uses, as runs of up to 128 columns
  (holes of a few columns are loaded too: cheaper than another burst). W must
  be packed as `W(n,k) = w[(n/16)*ws + 16k + n%16]`, so a k is 16 contiguous
  bytes per group; FC Prepare makes that copy (`npu_pack_weights()`).
* **REF** (flag 8192, with X_REGB after an LN launch with REF): X is used as
  `x - ref[k]` with a constant row `ref` that came with the LN's parameter
  block; the bias passed in includes `sum_k (ref[k] + x_off) * W(n,k)`, from
  Prepare. The LN side of `npu_sparse.v` notes which columns differ from `ref`
  in each pass, and the GEMM issues only those. W is loaded whole, so an op
  drops at most to its W stream time (FFN 1: 332 K -> 266 K). `ref[k]` runs
  down the 25 rows with the systolic skew, next to W.
* **Y_SUM** (flag 256): one more output row,
  `YS[n] = clamp8(MBQM((sum_t Y[t,n] << s) + add, mult, shift) + zp)`: the
  context row of a uniform attention, computed while V is written (it was a
  GEMM of its own that read V back).
* **NO_Y** (flag 16384, packed mode): Y goes to the X bank only (Y_XBANK,
  Y_XBANK_B) or only into the Y_SUM row, not to memory; the Y_SUM row is
  still written. The 8 to 16-byte writes of Y between the weight reads slowed
  the reads down. The driver sets it when the graph says Y has one reader, the
  next node, and that node's Prepare claimed it (`npu_claim()` in `npu.h`):
  FFN 2's sparse X, the LN engine's A, or a uniform attention's sum. Any other
  launch writes Y. `-DNPU_DISABLE_NOY` turns it off. host_sim fills such a Y's
  memory with 0x55, so a reader that was missed fails there.
* **ACC_BIAS / BIAS_KEEP** (flags 2048 / 4096): an M = 1 launch that adds its
  products to the bias banks instead of writing Y, and a launch that uses what
  is there. `AAML_SELF_ATTN` sums the columns of the uniform heads this way
  once, then runs the 125 rows over the other heads only.

### LN (op 2)
One launch is a whole LayerNorm of M x N with its residual ADD:
`x = a + b, m = mean(x), v = mean((x - m)^2), r = 1/sqrt(v + eps),
y = x*(r*gamma) + (beta - m*(r*gamma))`, with all the int8 roundings of the ten
TFLM ops.
* Three stages work on three rows at the same time, 4 elements per cycle:
  (1) x and its row sum; (2) the squared differences and their row sum, after
  a search of m among 255 thresholds; (3) the rest, after a search of r.
  A row takes N/4 cycles; 125 x 512 is 16 K cycles plus the parameter block
  (1739 words) and the pipeline.
* Each int8 step is a function of at most two int8 values. The engine uses a
  cheap fixed-point form of each (sums of two 16-entry tables per ADD input,
  one multiply for MUL and SQD). `ln_params.h` builds the constants in Prepare
  and compares the form with TFLM's arithmetic for every input pair; if one
  differs, the kernel uses the CPU reference path. The parameter block layout
  and the exact formulas are in the header of `npu_ln.v`.
* A or B can come from X bank region B (the FC output in front of it), and y
  goes there too (with `Y_BANK`), so the only DDR traffic is the other
  addend in and y out.
* Flags: one row of A or B for all rows, a row table for A, COPY (y = a, used
  for GATHER, the broadcast of a uniform head's context row), REF (above).
* It replaces the EWISE engine of rounds 7-61 (element-wise ops with two LUTs;
  a LayerNorm took four launches). ADD, SUB and MUL outside LayerNorms do not
  occur in the rewritten model and use the stock kernels.

### ROWOP (op 3)
* SOFTMAX reproduces TFLM's int8 softmax exactly. The CPU builds two tables
  per softmax parameter set: `exp(-d)` and the same value rescaled to Q12.
  - The hardware computes the row max while loading the row.
  - It then sums the table entries, 4 per cycle.
  - It runs gemmlowp's Newton-Raphson reciprocal, about 45 cycles, on a shared
    32x32 multiplier.
  - It writes 2 outputs per cycle.
  - Rows must have ≤ 511 elements so the sum stays below 2^28.
  - Two control FSMs (round 48): the front one sums row r + 1 (wait for the
    row, SUM, drain the SUM pipeline, hand the sum over) while the back one
    finishes row r (reciprocal, then OUT; for ROWSUM the int32 write). The
    front waits in its hand-over state until the back is idle and lane 0's
    operand stages (o1–o3) are empty; the reciprocal's `sh` is applied with
    `scale` at its end, so the previous row's outputs still in the pipeline
    keep theirs. The row buffer has 4 slots (row r in slot r % 4, rows
    fetched up to rows_done + 4) and two copies with the same writes, one
    read by SUM and one by OUT. A 125-column softmax row costs about 111
    cycles instead of 145 (SUM 32 + drain 5 + reciprocal 43 + OUT 63 in
    series before); ATTN_PRE 296 K → 228 K cycles per inference.
  - RECIP overlaps OUT (branch `exp/105mhz`, round 55): a middle FSM
    computes the next row's reciprocal while the back one writes this row's
    outputs. Both use lane 0's multiplier, shared cycle by cycle, and each
    OUT entry carries its row's max, scale and shift. ATTN_PRE 110.9 K →
    81.7 K cycles per call on the board (hw_sim: 71.7 cycles a 125-column
    row against OUT's 63).
* ROWSUM writes one int32 sum per row. MEAN uses it; its float tail stays on
  the CPU.
* Input remap (flag 5): the table read grows by 256 bytes G after E and S,
  and a registered stage after the read data replaces every row byte x by
  G[(uint8)x] before the row max and the row buffer (G stored as 64 words in
  four LUTRAM copies, one per byte lane). SOFTMAX(G[S]) is then one pass:
  `AAML_ATTN_PRE` version 2 puts its chain table G_m there, so the softmax
  input C is never written (model rewrite pass 9).

### Resources and timing (post-route)
Current version (round 66, 105 MHz):

| | LUT | FF | RAMB36 / RAMB18 | DSP |
|---|---|---|---|---|
| Whole design | 51,658 (81.5%) | 54,108 | 97 / 72 (133 of 135 tiles) | 240 (100%) |
| NPU | 27,210 | 26,390 | 95 / 38 | 236 |
| `npu_gemm` (with `npu_sparse`, 504 LUT) | 18,086 | 18,520 | 93 / 27 | 208 |
| `npu_ln` | 4,361 | 4,291 | 2 / 9 | 20 |
| `npu_rowop` | 3,363 | 1,918 | 0 / 2 | 8 |
| `npu_axi_rd` / `npu_axi_wr` | 310 / 658 | 265 / 603 | 0 | 0 |

The rest of this section is the history, newest version first where it says so;
figures that name EWISE are from before round 64.

* Round 49 (95 MHz): the NPU used 28.5 K LUT, 24.3 K FF, 97 RAMB36, 31 RAMB18 and 236 DSPs
  (GEMM 16.0 K LUT / 208 DSP, EWISE 7.3 K / 20, ROWOP 3.3 K / 8); with the
  CPU's 4 that was all 240 DSPs of the device (131.5 of 135 BRAM tiles;
  57.3 K of 63.4 K LUTs in the whole design). Round 49 added the GEMM
  P_OUTER emitter and packer (about 0.6 K LUT; the pass buffer reuses the
  bias banks, no BRAM), round 48 the ROWOP
  row buffer's second copy (1 RAMB18), round 47 the EWISE dedup tables
  (about 2.7 K LUT, mostly LUTRAM), round 45 X bank region B (25 RAMB36). Round 43 sized the EWISE and
  ROWOP row buffers for 512 columns (128 words per slot; the model's widest
  EWISE / ROWOP row is 512 / 125) and the GEMM bias banks for N ≤ 2048:
  −5.5 tiles (111.5 → 106), no cycle changes. Larger shapes go to the CPU. Packed GEMM added about 8 K
  LUTs (wrap counters, wider row capture and drain FIFO) and 8 RAMB36
  (16 W banks).
* Round 66 runs at 105 MHz: WNS +0.136 ns (WHS +0.005 ns) from a fresh clone
  with the unmodified `build_SoC.tcl`; 51.7 K LUT, 133 BRAM tiles, 240 DSPs
  (NPU 27.2 K LUT). The tightest NPU paths are long routes without logic (LN
  parameter tables, `dfifo` write address), not deep logic. 110 MHz: the
  same design failed by 0.48 ns on 15 CPU / AXI reader endpoints; those paths
  are rewritten here. A 110 MHz build with more NPU timing edits (round 67,
  not kept) still failed by 0.111 ns, on 4 CPU endpoints.
* **RAM inference trap (Vivado 2024.1).** A true dual-port RAM with one port
  shared by writes and reads through an address mux was synthesized without
  the mux: every write went to the read address. RTL simulation passes; the
  netlist and the board are wrong. Give such tables one write port and one
  separate read port (see the Rxs table in `npu_ln.v`).
* Branch `exp/105mhz` (round 63) ran at 105 MHz: WNS +0.075 ns (WHS +0.005 ns)
  from a fresh clone with the unmodified `build_SoC.tcl` (round 63; rounds
  57–62 had +0.022 ns, the same in two fresh-clone builds); 56.4 K LUT,
  131.5 BRAM tiles, 240 DSPs (NPU 27.9 K LUT). The worst path is the
  D-cache load-hit check (`idx_fast_w0` → the D-cache FSM). The changes that got it there are
  listed in README ("for 105 MHz", "for 100 MHz, second set").
* Round 49 ran at 95 MHz: WNS +0.119 ns (WHS +0.009 ns) with the
  course's unmodified `build_SoC.tcl` (which must not be changed), built
  from a fresh clone (twice, same result). Since round 49 (GEMM `P_OUTER`,
  LUT 90%) the worst path is the CPU's NPU command register
  (`npu_funct7_r`) → the NPU register file (9.85 ns of route). Round 48 had
  +0.315 ns with ROWOP's `ll_i` → G LUTRAM write address (9.4 ns of
  route). Round 47
  (LayerNorm dedup in EWISE, LUT 89%) had +0.136 ns with the worst path in
  the smartconnect read FIFO (`r_payld_fifo` → `mesg_reg`, 9.1 ns of
  route), not in the NPU. Round 45 had +0.275 ns;
  there the worst path was in the CPU (EX `pc_valid` → I-cache FSM), then a GEMM
  row's `upd3` → DSP CEP (+0.331 ns). Round 45 (X bank region B, BRAM 97%)
  kept X bank → `xv` at +0.70 ns. Round 44 had +0.297 ns (worst path the
  CPU's NPU command register → the NPU register file). Round 44
  (timing only) gave each of the 16 W banks its own copy of the read
  address (`wa_cp`, keep, loaded every cycle without an enable): round 43's
  worst path was the single `c_waddr` register driving all 16 banks, spread
  over the chip (route only, 9.2 ns, +0.141 ns); the copies' outputs now
  have +6.65 ns and their inputs +2.24 ns, no cycle changes. Round 43's
  smaller buffers had moved the placement. Round 42 gave +0.353 ns (worst
  path a GEMM row's control register → its DSPs' CEP / OPMODE). Round 42 (timing only) took the two tightest places out of
  the list: the drain's last-group test is a register (`d_lastg`) instead
  of a `dg == NG − 1` compare in front of `do_pop` (+0.188 → +0.931 ns),
  `xv` is copied per DSP (its sign bit drove 10 B inputs of 4 DSPs, fanout
  44; +0.264 → +2.455 ns) and `xo` reaches the rows in two levels; +1.4 K
  FF, no cycle changes. Round 41 gave +0.188 ns (worst path the drain,
  `NG` → `d_gaddr` enable, 10 logic levels). Round 40 gave
  +0.335 ns (worst path in the CPU). Round 39 gave +0.151 ns (worst: GEMM
  `xv` → DSP B input, 9.4 ns of route and no logic; second `xo` → `xv`),
  round 38b +0.240 ns. The fix (round 40) gives each GEMM row its own copy
  of `xo` and two copies of `xv` (DSPs 0–3 and 4–7), kept apart with
  `keep`; +450 FF, no cycle changes.
  Before the D-cache rewrite below, the chain-mode NPU gave −0.008 ns
  (tag RAM → compare → `dcache_data_vld_o`), and with only `data_vld`
  rewritten −0.199 ns (the path moved to `ns == IDLE` → `idx_cpu_w0/w1`).
  The round-30 design gave +0.267 ns. At 100 MHz an earlier design gave +0.031 ns (with the D-cache reset walk),
  +0.188 ns before it and +0.115 ns before the EWISE row sums (placement
  noise). Packed GEMM alone
  gave +0.182 ns in the development tree but −0.428 ns from a fresh clone
  (the tree's regenerated block-design files change placement); the two CPU
  fixes below closed it. +0.022 ns before packed GEMM, +0.079 ns before the
  4-lane EWISE. At 95 MHz
  it was +0.023 ns, at 90 MHz +0.119 ns, at 85 MHz +0.045 ns (+0.205 ns for
  the same logic before dead code was removed: placement noise). At 80 MHz
  it was +0.248 ns; +0.337 ns before the EWISE B row table
  (builds vary by about ±0.3 ns). It was +0.045 ns at 80 MHz before the EX
  forwarding select was registered, +0.171 ns at 75 MHz, +0.234 ns at
  70 MHz and +0.133 ns at 65 MHz.
* Fix that restored the 95 MHz margin after round 39: per-row `xo` copy and
  two `xv` copies per GEMM row (fanout of the X value to the DSP B inputs).
* Fixes that made 70 MHz fit:
  - NPU: `max_fanout` on the GEMM row-capture enable and X-bank write port;
    `NW - 1` precomputed in ROWOP; EWISE LUT writes registered.
  - CPU: the instruction queue accepts on `~full` only; the D-cache fast-path
    test is registered; the RAS term is ORed into `redirect_valid_o` without
    passing through `redirect_flush` again (README lists the details).
* Fixes that made 75 MHz fit (all keep the cycle-level behavior):
  - ROWOP: the row max is two pipeline stages (word max, then running max).
  - D-cache: the tag/valid/dirty/LRU RAM index is selected by registers made
    from the next state, not by decoding `cs` (three LUT levels in front of a
    360-load net). Each way has its own copy of the select register.
  - Instruction queue: entries are written without the flush (branch
    redirect) in their clock enable; a flush resets the pointers anyway.
  - After these, the worst path reported is inside the MIG memory
    controller (`u_tempmon`, +0.171 ns).
* Fixes that made 80 MHz fit (README lists them per file):
  - Local reset trees in `CPU.v` and `NPU.v` (async assert, 2-cycle
    release, `max_fanout`).
  - SRT divider output registered (one more cycle per divide).
  - RAS stack write without `fire`; D-cache RAM write data selected by
    `mem_wr` only; way select of the load data registered.
  - Branch unit on the current cycle's forwarded operands.
  - Then the critical paths all started at the EX forwarding select
    (rd == rs compare → forwarding mux → branch compare → redirect →
    fetch-side clock enables, or → ALU / multiplier), at −0.27 to −0.49 ns
    once the write-burst change moved the placement. The select is now
    computed while the instruction is in ID, from the MEM / WB contents of
    the next cycle, and registered with it; the I-cache output register no
    longer has the redirect in its clock enable. +0.337 ns.
* Fixes that made 85 MHz fit (README lists them per file):
  - D-cache RAM index in IDLE: one LUT picking MEM's EX/MEM address
    register or the MMU address by a per-way register of MEM's next-cycle
    select (−0.212 → −0.188 ns).
  - No second memory instruction is admitted behind an in-flight one, even a
    known hit. That shortcut put the tag compare → hit → admission →
    instruction-queue CE path at the top (+0.205 ns without it, +0.5% cycles).
* Fixes that made 90 MHz fit (from −0.164 ns):
  - D-cache data RAM bypass: the address match and the write enable are
    registered separately, so the late store enable (hit → write) reaches a
    flop's D input instead of its synchronous-set pin.
  - Branch / JAL / JALR target from a dedicated adder, not the ALU output.
* Fixes that made 95 MHz fit (from −0.425 ns; README lists them per file):
  - Multiplier in two stages (operands registered, +1 cycle per multiply).
  - `req_inst` (instruction-queue pop) without the redirect term; the
    queues flush on that edge anyway.
  - Refill / write-back states use a registered copy of the LRU bit.
  - Store hits write the D-cache data RAM one cycle later from registered
    enable / index / mask / data; a following load gets the bytes through
    the RAM's read-during-write bypass.
  - Besides golden, a temporary CPU stress test (random M-extension ops with
    edge operands; mixed-width stores and loads with evictions) matched the
    host on every checksum.
  - Added with the EWISE chain mode (round 38, from −0.008 ns): the D-cache's
    `data_vld` and the `ns == IDLE` term for `idx_cpu_w0/w1` are written with
    the tag compare results entering last (same functions, checked by
    enumerating every state and input combination).
* Fixes that made 100 MHz fit (from −0.753 ns over builds a–i; README lists
  them per file). The wall was branch compare → mispredict → frontend
  (PC, instruction queues, I-cache FSM), ID's and EX's ~400 clear/enable
  loads, the RAS pointer and the BTB counters, about 0.9 ns too long:
  - The EX redirect, `fence.i` invalidate and BTB training reach the
    frontend from registers one cycle later (+1 cycle per mispredict).
  - ID and EX drop the wrong path on the cycle after the redirect
    (`ex_redirect_q`), so the compare drives only EX's control bits; EX
    bubbles keep their wide data registers; the RAS undoes a wrong-path
    move one cycle later.
  - Smaller ones: ID's memory-op flag predecoded before the ID register;
    ALU shift amount and subtract carry; divider input stage; ROWOP tail
    mask in parallel; D-cache load word mux, store write without the other
    way's compare, two-cycle `COH`; I-cache tag/valid read through a
    register.
  - Board: 96,245,415 cycles (+0.48%), 962 ms. Golden plus the CPU stress
    test, extended with control flow (recursion deeper than the RAS,
    indirect calls, data-dependent branches).
* Fixes that kept 100 MHz with packed GEMM (from −0.428 ns, fresh clone;
  no cycle change):
  - D-cache: IDLE's valid / dirty / LRU updates (flush, invalidate,
    store-hit dirty, LRU on a hit) are written one cycle later from
    registers, through LUT RAMs with separate read and write addresses; a
    read of the same set in that cycle takes the pending value (bypass).
    The tag compare no longer drives these write enables.
  - EX: the destination register `reg_rd` is not cleared on a bubble, so the
    branch mispredict no longer reaches its D input.
  - Board: golden 5/5 and the CPU stress test matched.
* Keeping 100 MHz with the 4-lane EWISE (from −0.283 ns over builds a–e):
  the larger NPU moved the CPU's placement and its thinnest paths failed.
  - EWISE lookup tables in block RAM instead of 8 distributed-RAM copies
    (−1.7 K LUT).
  - EX's registered forwarding select no longer cleared by `EX_clear` (a
    bubble's select is never used, like its data registers).
  - Fast-path load: byte / sign selects decoded from the held mask and ctrl
    so the data passes one LUT for the sign bit and one for each result bit,
    and WB's result mux is selected by registered state (`mem_busy`,
    `mem_fast_active`) instead of the completion strobe.
  - Board: golden plus the CPU stress test matched the host.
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
| AAML_HEAD_BMM (custom, from the model rewrite) | `head_bmm.cc`: one `npu_gemm_launch()` per head on column blocks of the FC outputs (row stride 512). Not in the current model: pass 12 folds it into `AAML_SELF_ATTN` |
| AAML_ATTN_PRE (custom, model rewrite) | `attn_pre.cc`: version 2 (pass 9, the softmax folded in): one ROWOP SOFTMAX with the chain table as input remap; version 1: CPU table lookup; CPU chain + `fast_softmax_int8()` fallback for a non-uniform mask. Not in the current model either (pass 12) |
| AAML_UNIFORM_ATTN (custom, model rewrite) | `uniform_attn.cc`: the softmax row is computed in Prepare (constant mask); the context row is summed by the FULLY_CONNECTED that computes V (`Y_SUM`) and copied by one LN COPY launch. Otherwise p·V as an m = 1 GEMM per 256 output columns, or the CPU |
| AAML_SELF_ATTN (custom, model rewrite) | `self_attn.cc`: Q·Kᵀ per head, uniform heads found from the GEMM's min / max, softmax and P·V for the others, then the output projection (`ACC_BIAS` for the uniform heads' columns) |
| AAML_LAYER_NORM (custom, model rewrite) | `layer_norm.cc`: one LN launch; parameters built and checked in Prepare (`ln_params.h`); reference code on the CPU as fallback |
| RESHAPE | `npu_copy_bytes()` for ≥ 8 KB; `memcpy` otherwise (one tiny one left) |
| SOFTMAX | `fast_softmax_int8()` → ROWOP; table-driven CPU code as fallback |
| MEAN (last axis) | `fast_row_sums_int8()` → ROWSUM, then `fast_mean_tail_lookup()` with the `MeanTailTable` from Prepare |
| RSQRT, TANH (int8) | 256-entry table built in Prepare from the stock code (`elementwise.cc`, `tanh.cc`) |
| GATHER (int8 rows of a constant 2-D table) | `npu_gather_rows_int8()` (`gather.cc`): one LN COPY launch with a row address table |
| everything else | stock TFLM |

* MEAN tail: the float expression `clamp(round(sum/inner*scale+bias)+zp)` is
  monotone in the row sum, so for scale > 0 it is a step function with at
  most 255 steps. `fast_mean_tail_build()` (called from MEAN Prepare) finds
  each step's first sum by evaluating the expression itself: start at an
  estimate, gallop outwards, then bisect.
  - If all steps lie within 2048 consecutive sums, it also fills a byte
    table indexed by the clamped sum. In this model the scales are 100–2300,
    so the range is at most about 1,300 sums.
  - Eval (`fast_mean_tail_lookup()`) is then one clamp and one load per row.
    Otherwise it is an 8-step binary search over the steps, which measured
    about 94 cycles per row on the board.
  - Under `HOST_SIM` both lookups are checked against the expression for
    every possible row sum. The previous version used 64-bit fixed point with a float fallback
  near rounding boundaries. This model's MEAN scales are 100–2300, so 0–64 of
  125 rows per call fell back to soft-float (about 1,000 cycles each).
* `fast_memcpy.cc` replaces `memcpy` with word copies.
* `op_profiler.cc` prints per-op cycles, with the NPU-busy and
  cache-maintenance parts, when built with `-DOP_PROFILE`.
  `-DOP_PROFILE_TRACE` adds one line per node.
* `step_profiler.h` times the steps inside one kernel with `-DSTEP_PROFILE`
  (`STEP_BEGIN` / `STEP_MARK` / `STEP_INFO` / `STEP_END`, one `[STEP]` line
  per call with cycles / NPU / cache per step; without the flag the macros
  are empty). `layer_norm.cc` uses it for its ten steps;
  `tools/board/step_sum.awk` sums one sample. A separate flag from
  `OP_PROFILE` because the printing falls inside the op's `[PROF]` time.
  `-DMODEL_SAMPLE_LIMIT=n` runs only the first n samples.
* Kill switches for A/B testing: `-DNPU_DISABLE_ROWOP`, `-DNPU_DISABLE_HEAD_SKIP`,
  `-DNPU_DISABLE_REF`.

**Rule:** every modified TFLM file must live under `tflm_patches/`. The build
copies it over the TFLM tree.

### Model rewrite (`tools/model_rewrite/`)
The board runs `Platform/sw/models/bert_medium_int8_fold.tflite`
(`MODEL_FILE` in `project.mk`), produced from the stock model by
`tools/model_rewrite/run.sh`. `tools/model_rewrite/README.md` maps each
pass to its source file. Every pass keeps the outputs byte-identical for
any input. Passes 1–2 only change memory layout, pass 3 fuses attention,
pass 4 limits the last layer to the [CLS] row, pass 5 fuses LayerNorms, and
pass 6 folds the residual ADD in front of each LayerNorm into it, pass 7
replaces MULs whose output is the same for every input by constants, and
pass 8 drops a STRIDED_SLICE that copies its whole input in front of an FC,
pass 9 folds each SOFTMAX into the `AAML_ATTN_PRE` in front of it, and
pass 10 moves an FC next to the earlier FCs on the same input.
1. 32 RESHAPEs between FULLY_CONNECTED and TRANSPOSE are removed. TRANSPOSE
   reads the FC output, or writes the FC input, directly. The patched
   `transpose.cc` derives the 4-D shape from the side that has the
   permutation's rank.
2. Each BATCH_MATMUL whose operands or output pass through a `[0, 2, 1, 3]`
   TRANSPOSE becomes the custom op `AAML_HEAD_BMM` (registered in
   `tflm_ops.cc`). Head h of a "folded" tensor `[T, H*D]` is its column block
   `[h*D, (h+1)*D)`, which the GEMM reads or writes through its row stride.
   The requantization is TFLM's BATCH_MATMUL multiplier, and `head_bmm.cc`
   has a CPU reference fallback. The heads together write the whole output,
   so cache maintenance is done once per tensor, as for a contiguous output.
3. **Attention.** In front of each softmax is the chain
   `MUL(S, 0.125) → ADD(mask) → ADD(c2)`.
   - **Uniform attention (6 of 8 layers).** In these layers the MUL gives
     one int8 value for all 256 scores: `s_S · c1 / s_A` is tiny. The
     softmax input then depends only on the mask, so every softmax row is
     the same, and so is every row of the context P·V.
     - The block (Q/K projections, Q·Kᵀ, chain, softmax, P·V) becomes
       `AAML_UNIFORM_ATTN(V, mask, c1, c2)` (`uniform_attn.cc`).
     - It computes one softmax row (TFLM ADD and SOFTMAX parameters) and
       one context row: an NPU GEMM with m = 1 that reads V in place as a
       transposed weight.
     - The output projection then runs on that single row, and the residual
       ADD broadcasts it.
     - Prepare checks the MUL property again with TFLM's MUL arithmetic and
       fails otherwise.
   - **The other 2 layers.** The chain becomes
     `AAML_ATTN_PRE(S, mask, c1, c2)` (`attn_pre.cc`).
     - If all mask values are equal, the op is one table lookup per score:
       `G_m` is the composed chain tabulated with TFLM's MUL/ADD code.
     - The mask values are always equal here, because the mask chain's own
       `MUL(·, −10000)` returns one value for every input.
     - Otherwise the CPU evaluates the chain per element.
   - Both kernels take the parameters of the replaced MUL/ADD ops from
     `op_params.{h,cc}`, which calls the same TFLM functions as the stock
     kernels.
4. **[CLS] row only.** The classifier slices row 0 of the last encoder output.
   The tool walks back from that STRIDED_SLICE through row-wise ops (ADD,
   SUB, MUL, SQD, RSQRT, FC, MEAN over the last axis). This covers the last
   residual ADDs, both LayerNorms and the FFN: 24 ops (the tool's count).
   - It inserts a STRIDED_SLICE of row 0 for each `[1, T, *]` or `[T, *]`
     input that comes from outside the region. There is one: the previous
     layer's output. The last layer's attention is uniform (pass 3), so its
     context and output projection are already one row. (Before uniform
     attention the count was 25 ops with a second slice, of the context.)
   - The region's tensors get a row extent of 1.
5. **LayerNorm.** The ten ops of each LayerNorm (x → MEAN → SQD → MEAN →
   ADD(eps) → RSQRT → MUL(γ) → MUL(x, ·) and MUL(m, ·) → SUB(β, ·) → ADD)
   become `AAML_LAYER_NORM(x, γ, β, eps)` (`layer_norm.cc`), matched from each
   RSQRT with every intermediate used only inside the pattern. The kernel
   gets the parameters of the ten ops from `op_params.{h,cc}`. It runs
   after pass 4, so the last LayerNorm is matched with its row-0 shapes.
6. **Residual ADD.** Every LayerNorm input x is a residual ADD(a, b) that
   nothing else reads, so the ADD is folded in: `AAML_LAYER_NORM(a, b, γ, β,
   eps)` (custom_options version 2, x's quantization appended). The kernel
   computes x itself with the ADD's stock parameters (`AddOpParams`), in the
   LN engine's first stage or in the CPU fallback.
   `--no-addln` turns this off.
7. **Constant MULs** (`pass_const.cc`). A MUL with a constant int8 scalar
   operand (per-tensor, no fused activation) is run with TFLM's
   `QuantizeMultiplier` and `MulElementwise` on all 256 values of its other
   input; if all results are equal, its output becomes a constant tensor and
   the MUL goes, followed by every op left without readers. Here: the mask's
   `MUL(·, −10000)` is always 127, so the mask chain (CAST, SUB, QUANTIZE,
   RESHAPE, MUL) is gone and `AAML_UNIFORM_ATTN` / `AAML_ATTN_PRE` see a
   constant mask. `AAML_UNIFORM_ATTN` then computes its softmax row in
   Prepare. `--no-const` turns this off.
8. **Identity STRIDED_SLICE** (`pass_slice.cc`). A STRIDED_SLICE with begin
   0, stride 1 and no dropped element, read only by FULLY_CONNECTED data
   inputs, is removed and the FCs read its input (FC ignores its input's
   shape). Here: the classifier's `[:, 0, :]` on the already one-row last
   layer output. `--no-slice` turns this off.
9. **ATTN_PRE + SOFTMAX** (`pass_attnsm.cc`). An `AAML_ATTN_PRE` whose output
   C is read only by an int8 SOFTMAX becomes `AAML_ATTN_PRE` version 2 with
   the SOFTMAX's output; its options gain C's quantization and the softmax
   beta, and the kernel gets the softmax parameters from TFLM's
   `CalculateSoftmaxParams`. On the NPU it is one ROWOP softmax with the
   chain table as input remap (ROWOP flag 5). `--no-attnsm` turns this off.
10. **FCs on one input back to back** (`pass_order.cc`). An FC whose data
    input an earlier FC also reads (other inputs constant) moves to right
    after the run of FCs on that input; only the execution order changes.
    Here: the V projections of the two non-uniform layers, which then reuse
    the GEMM's X (`X_KEEP`). `--no-fcorder` turns this off.

11. **Neuron order**, 12. **`AAML_SELF_ATTN`**, 13. **output projection into
    it**, 14. **reference rows**: see `tools/model_rewrite/README.md`.

Unused tensors and buffers are removed (`RemoveUnusedBuffers`). Result:
358 → 65 ops (71 after pass 10).

Check: `tools/host_sim/build/host_sim -r N` runs N random inputs (token ids
uniform over the vocabulary; masks are a leading run of 1s, or random 0/1
every 4th trial) and prints the raw output bytes. Build it once with
`MODEL=<abs path>/bert_medium_int8.tflite` and once with the rewritten
model, then diff the two outputs. They are identical over 200 trials
(191 distinct outputs).

## 4. Cache coherence (important when adding kernels)

The NPU sees DDR, while the CPU may hold dirty lines.

**Hardware part (writes).**
* Before `npu_axi_wr` sends the AW for a 32-byte line, it sends that line's
  address on `coh_req_o/coh_line_o`. The path is NPU → `CPU.v` →
  `Backend_top.v` → `dcache_pro.v`.
* The D-cache invalidates the line in a one-cycle `COH` state and acks. Any
  dirty copy is dropped.
* Requests may come at any time (since round 53; before, only while the CPU
  was stalled in WAIT). The D-cache takes one only when the MEM stage is idle
  (`~mem_busy`) and enters `COH` only from IDLE with no CPU request. An
  access EX dispatches while the cache may be in COH / COH_WR is held back in
  `MEM.v` (its `req_p` stays set while `dcache_coh_busy`, which is
  `dcache_coh_req` delayed by one or two cycles, in `Backend_top.v`) and sent
  when the cache is back in IDLE, so the CPU never sees a busy cache. This matters because the
  cache's ready output is not used by the pipeline.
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
* **Deferred ops** (`npu_defer_next()`, round 52): while an op is pending
  the CPU must not load or store any line the op writes, including the
  other bytes of its partial edge lines. A load there could cache the line
  again between the invalidation and the NPU's write, and the CPU would
  then keep stale data. `npu_sync_if_touches(p, len)` syncs if `[p, p+len)`
  shares a line with the pending op's outputs (ATTN_PRE's mask read uses it).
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
log uses 8,000,000; this version needs about 9.4 MB. Set it in `Platform/sw/project.mk`:

```
TENSOR_ARENA_SIZE := 17000000      # Prepare keeps reordered FFN 2 weights
APP_DEFINES += -DOP_PROFILE -DMODEL_SAMPLE_LIMIT=1   # optional
```

`Platform/sw/runtime/linker.ld` also places `.sdata/.sbss/.srodata` inside
the zeroed `.data/.bss` sections. Before that fix, small static variables
started with garbage.

**Code and data layout matter (about 2%).** The CPU has a 16 KB 2-way
I-cache, and the per-node code was spread over about 70 KB. An unrelated
code change could therefore move the 5-sample total by ±1%. Code placement
even changed the NPU time of memory-bound NPU ops. `linker.ld` now handles
this:
- It puts the hot code (NPU driver, interpreter loop, the kernels this model
  uses) first in `.text`.
- It puts `.rodata` and `.bss` (tensor arena first) at fixed addresses.

If you add a kernel that runs per node, add its object file to the hot list.
To compare two versions, look at the steady-state samples (1–4). A board
re-run of the same binary varies by only about 0.1 M.

Every table (LN parameter blocks, softmax exp tables, row-sum table) is built in the
kernels' Prepare (`ln_build`, `fast_softmax_prewarm`,
`fast_row_sums_prewarm`). The host simulation prints how many tables were
built during Invoke, and that number should be 0.

| Flow | Command | Time |
|---|---|---|
| Fast RTL check (Verilator, 271 cases) | `tools/hw_sim/vl/run.sh` (env `STALL`, `LAT`, `MAXOUT`, `SEED` set the bus) — needs a prior `make sw_build` (for gemmlowp headers) | ~1 min |
| RTL testbench (xsim, the same 271 cases, without / with random AXI stalls) | `tools/hw_sim/run_parallel.sh` → `PARALLEL_PASS` (several xsim processes), or `tools/hw_sim/run.sh 0` and `run.sh 1` in one process each (the argument is the STALL value, default 1) — needs Vivado on PATH and a prior `make sw_build` | about 3–4 h with 9 processes |
| Host simulation (C model of the NPU, 5 samples) | `cd tools/host_sim && make -j16 && ./build/host_sim 5` | ~10 s |
| Rewritten model vs stock model on random inputs (+ 5 golden) | `tools/host_sim/compare_models.sh [N]` → prints IDENTICAL / DIFFERENT | ~2 min |
| Regenerate the rewritten model | `tools/model_rewrite/run.sh` (see `tools/model_rewrite/README.md`) | ~10 s |
| List a model's ops | `tools/model_rewrite/list_ops.py <model.tflite> [first] [last]` | |
| **Board, grading-style 5 samples** | `tools/board/run_eval.sh <name>` (`DEFS="-DOP_PROFILE ..."` for a profile). Builds with the committed `project.mk`, runs, prints pass count, cycles and `Time (...): N ms`. Logs go to `../logs/runs/final_<name>.log` | ~4 min |
| **Board, program once and `make run` 4 times** (A, A, B = samples reversed, A; after CPU / cache / boot changes) | `tools/board/rerun_test.sh [name]` → `RERUN_OK` | ~25 min |
| **Board, CPU stress test** (M extension, mixed-width loads/stores with evictions, control flow; compared with a host build) | `tools/board/cpu_stress/run.sh [name]` → `STRESS_MATCH` | ~5 min |
| Bitstream | `make prog` (or the Vivado batch flow in `Platform/hw/build_SoC.tcl`) | ~13 min |
| Board, unattended | `tools/board/run_board.py --bin Platform/build/sw/main.bin --bit Platform/build/out.bit --keys t --until "Total for"` | ~10 min (upload) |

When you change the RTL, add a case to `tools/hw_sim/gen_tests.cc`. When you
change an op's semantics, update the C model in
`tools/host_sim/npu_model.cc` and `npu.h` too.

## 6. Where the time goes (round 66)

`OP_PROFILE` with `NPU_TRACE` on the board, 105 MHz, sample 1: 5.25 M cycles.
The NPU's own op cycles add up to 5.23 M (99.6%), so it is almost never idle.
Earlier profiles are in NOTES.md (one per round).

The CPU and the NPU overlap, so an op's `[PROF]` cycles include waiting for
the launch of the op before it. The NPU column (the cycles WAIT returns, by
node, from `tools/board/npu_trace.py`) shows where the work is.

| Op | NPU | Share | `[PROF]` | Notes |
|---|---|---|---|---|
| FULLY_CONNECTED (36) | 4.34 M | 83.0% | 3.37 M | FFN 1 without REF 332 K each (5), with REF 266 K (2); FFN 2 34–112 K (7, sparse; 328 K without skipping); Q / K / V 69–85 K (12); m = 1 layers 0.75 M, bound by the W stream (4 B/cycle). Where nothing is skipped it runs at 96–99% of the DSP or W-stream bound. |
| AAML_LAYER_NORM (17, with the residual ADD) | 0.44 M | 8.5% | 0.78 M | about 29 K per 125-row launch against 16 K of compute: DDR reads and writes interleave |
| AAML_SELF_ATTN (2) | 0.42 M | 8.0% | 0.55 M | Q·Kᵀ 10.2 K per head (16; requant-bound, 2 values/cycle); 4 heads needed the softmax (11.2 K each) and P·V (8.4 K each) in this sample; the rest is the output projection |
| GATHER (1) | 0.03 M | 0.5% | 0.04 M | LN COPY |
| AAML_UNIFORM_ATTN (6) | 0.003 M | 0.1% | 0.39 M | copies one row; the `[PROF]` time is almost all waiting for V's FC |
| STRIDED_SLICE, TANH, DEQUANTIZE | – | – | 0.12 M | on the CPU |

The number of skipped columns and heads depends on the input: the 5 samples
take 5.35–6.21 M cycles.

* **Clock:** allowed in 5 MHz steps via `PLATFORM_CLOCK_HZ` in
  `Platform/sw/app/platform_config.h`. Slack must stay ≥ 0. The current
  version runs at 105 MHz (+0.136 ns from a fresh clone); 110 MHz failed by
  0.48 ns (round 64b) and 0.111 ns (round 67), and builds vary by about ±0.3 ns
  (section 2). Any negative slack zeroes the basic score, so check a fresh
  clone (`tools/hw_build_only.sh`) before raising the clock.

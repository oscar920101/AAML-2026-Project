# Final Project: BERT-Medium Accelerator

## Summary

| | |
|---|---|
| Result | 5 / 5 public tests PASS (outputs identical to the golden values) |
| Latency, 5 samples | **272 ms** (28,621,398 cycles at 105 MHz); baseline about 4,049 s |
| Clock / timing | 105 MHz, WNS +0.136 ns, WHS +0.005 ns (fresh clone, unmodified `build_SoC.tcl`) |
| How to run | the course flow, unchanged: `make prog`, then `make run`, menu `t` |
| Resources | 51.7 K / 63.4 K LUT, 133 / 135 BRAM, 240 / 240 DSP (NPU: 27.2 K LUT, 236 DSP) |

- **NPU** (`Platform/hw/srcs/NPU.v`, `npu_*.v`), driven by the patched
  `batch_matmul.h` and `fully_connected.h` (`Platform/sw/tflm_patches/`):
  - GEMM engine for FULLY_CONNECTED and BATCH_MATMUL (200 DSPs; two output
    channels per DSP for FULLY_CONNECTED). A GEMM on the same input as the
    previous GEMM, or on the output of the LayerNorm just before it, reuses
    the input already in its buffers (flag `X_KEEP`, details below).
    Input columns that contribute nothing to a pass of 25 rows are skipped
    (the second FFN layer, and layers after a LayerNorm whose output has
    constant columns).
  - LayerNorm engine: a whole int8 LayerNorm with its residual ADD in one
    pass, 4 elements per cycle, with nothing stored in between. It also
    copies rows (GATHER, broadcast).
  - Row engine for SOFTMAX and MEAN, with an optional 256-byte input table
    (the attention score chain in front of the softmax).
  - It reads and writes DDR directly over its AXI master; extra non-AXI wires
    invalidate the CPU's D-cache lines it writes.
- **Software:** fused LayerNorm and attention ops, an offline rewrite of the
  model that is bit-exact for any input, Prepare-time tables, and CPU / NPU
  overlap (the CPU prepares the next op while the NPU still runs; details
  below).
- **Design notes and results:** [`docs/NPU_DESIGN.md`](docs/NPU_DESIGN.md);
  log of every optimization round: [`NOTES.md`](NOTES.md).

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

- **This submission uses a custom model and a custom memory layout.**
  - Model: `Platform/sw/models/bert_medium_int8_fold.tflite`, selected by
    `MODEL_FILE` in the committed `Platform/sw/project.mk` (details below).
  - Converted header: the unchanged `Platform/sw/Makefile` converts the
    `.tflite` into `Platform/build/sw/generated/model_data.h` and
    `Platform/build/sw/model_data.c` during `make run`. The generated `.c`
    is about 190 MB of text, more than
    GitHub's 100 MB file limit, so it is not committed. It comes only from
    the committed `.tflite`.
  - Memory layout: the rewritten model's tensor layout (below) and
    `Platform/sw/runtime/linker.ld` (see "Software memory layout").
- **Build settings:** `Platform/sw/project.mk` is committed with `git add -f`.
  It sets `TENSOR_ARENA_SIZE := 17000000`: the default 262,144 bytes is
  too small for this model, and Prepare also keeps a reordered copy of each
  second FFN layer's weights there (1 MB each, see "Sparse FFN"). It also sets
  `MODEL_FILE := bert_medium_int8_fold.tflite` (see the next item).
- **Custom model (offline graph rewrite; bit-exact for any input):**
  `Platform/sw/models/bert_medium_int8_fold.tflite` is generated from the
  stock `bert_medium_int8.tflite` (still in the repo) by
  `tools/model_rewrite/run.sh`. No weight value or quantization parameter is
  changed. The rewrite changes memory layout, fuses ops, limits the last
  layer to the [CLS] row, and reorders the FFN neurons and the attention heads
  (rows and columns of the weights move together, so every output is the same
  integer sum in another order). The custom ops are in
  `Platform/sw/project/` and are registered in `tflm_ops.cc`:
  - 32 RESHAPEs next to the attention TRANSPOSEs are removed. A RESHAPE only
    reinterprets a contiguous buffer, and the patched `transpose.cc` takes the
    4-D shape from the side that has the permutation's rank.
  - The 16 attention BATCH_MATMULs and their `[0, 2, 1, 3]` TRANSPOSEs become
    `AAML_HEAD_BMM` (`head_bmm.cc`). It computes the same per-head matmul with
    TFLM's BATCH_MATMUL requantization, reading and writing each head's
    column block in place instead of transposing. (The later passes replace
    all of them: see `AAML_UNIFORM_ATTN` and `AAML_SELF_ATTN` below.)
  - **`AAML_UNIFORM_ATTN` (`uniform_attn.cc`), 6 of 8 layers.** In these
    layers the score chain's `MUL(scores, 0.125)` gives the same int8 value
    for all 256 possible scores, so the softmax input depends only on the
    mask. Every softmax row, and every row of the context P·V, is then the
    same.
    - The block (Q/K projections, Q·Kᵀ, score chain, softmax, P·V) becomes
      one op with one softmax row and one context row. The NPU sums that
      context row while it writes V (the FULLY_CONNECTED in front), and the
      op copies it; if that is not possible it is an NPU GEMM with one row.
    - The output projection runs on that row, and the residual ADD
      broadcasts it.
    - Prepare checks the MUL property again with TFLM's arithmetic.
    - When the mask input is a constant tensor (pass 7 below makes it one),
      the softmax row is computed once in Prepare with the stock
      `reference_ops::Softmax` and the same ADD parameters.
  - **`AAML_ATTN_PRE` (`attn_pre.cc`), the other 2 layers** (an intermediate
    step; pass 12 puts it into `AAML_SELF_ATTN`). In front of each
    softmax, the `MUL(scores, 0.125) → ADD(mask) → ADD(c2)` chain becomes one
    custom op.
    - When the mask tensor is uniform, the chain is a single 256-entry table
      lookup per score, tabulated with TFLM's MUL/ADD arithmetic. The mask is
      always uniform with this model's quantization: the mask's own
      `MUL(·, −10000)` returns one value for every input. Since pass 7 the
      mask is a constant tensor, so Prepare builds this table.
    - Otherwise the CPU evaluates the chain per element.
    - The SOFTMAX after it is folded in (pass 9, `AAML_ATTN_PRE` version 2):
      the NPU's row engine maps every score through the chain table as it
      loads the row (ROWOP input remap) and then runs the stock softmax
      arithmetic, so the chain's output is never stored. The softmax
      parameters come from TFLM's `CalculateSoftmaxParams`.
  - **[CLS] row in the last layer.** The classifier reads only row 0 of the
    last encoder output. The 24 row-wise ops after the last attention
    (residual ADDs, two LayerNorms, FFN) therefore run on row 0 only, behind
    an inserted STRIDED_SLICE of the previous layer's output (the last
    layer's attention is uniform, so its context is already one row). The
    TAs allow computing only the [CLS] row in the last layer.
  - **`AAML_SELF_ATTN` (`self_attn.cc`), the 2 non-uniform layers (passes
    12-13).** The Q·Kᵀ, softmax and P·V ops and the output projection of a
    block become one op.
    - Uniform heads are skipped dynamically, for any input. The chain in
      front of the softmax maps long ranges of scores to one value. The NPU
      reports the smallest and largest score of each head; if the chain table
      is constant between them, every softmax input is the same, so every row
      of the softmax is one constant row (computed in Prepare with the
      reference kernel) and every row of the context is the same vector.
      That vector is the requantized column sum of V, which the NPU computes
      while it writes V.
    - The output projection computes the part of the uniform heads once (they
      are the same in all rows) and adds it to the other heads' part in 32-bit
      arithmetic, before the requantization.
    - Pass 13 also reorders the heads so that the ones that are often
      non-uniform lie next to each other.
  - **`AAML_LAYER_NORM` (`layer_norm.cc`), all 17 LayerNorms.** TFLite
    writes each LayerNorm as ten ops (MEAN, SQUARED_DIFFERENCE, MEAN, ADD,
    RSQRT, three MULs, SUB, ADD). The custom op takes them and the residual ADD
    in front (passes 5-6) and runs the whole chain in one launch of the NPU's
    LayerNorm engine. Every int8 step keeps its own requantization: the
    engine computes each one in a cheaper fixed-point form, and Prepare builds
    the constants and checks that form against TFLM's arithmetic for every
    possible input pair (`ln_params.h`). If a check fails, the op runs the
    reference code on the CPU.
  - **On-chip hand-over.** The LayerNorm engine also writes its output into
    the GEMM's input buffers, so the FULLY_CONNECTED after it does not read X
    from memory (`X_KEEP`); the first FFN layer does the same for the second,
    and the second FFN layer and the attention output for the next LayerNorm.
    A GEMM output that only the NPU reads this way (its one reader is the
    next op, which takes it from inside the NPU) is not written to memory.
    Prepare decides this from the graph alone, not from the data; every other
    tensor is still written as usual.
  - **Sparse FFN (pass 11).** The first FFN layer's activation sets most
    outputs to the zero point. The NPU notes the columns that are at the zero
    point in all 25 rows of a pass; the second layer skips them, and does not
    load weight columns that no pass needs. The result is the same (each
    skipped term is 0 * w). Pass 11 reorders the 2048 neurons of each block so
    that the often active ones are next to each other and load in long bursts.
  - **Reference rows (pass 14).** In the last layers many columns of a
    LayerNorm's output hold the same value in all tokens. Each such op carries
    a constant row `ref`, and the FULLY_CONNECTEDs on its output compute
    `sum (x - ref) * W` with the bias `b + sum (ref + x_off) * W` from Prepare:
    the same integer for any x and any `ref`. Columns where x equals `ref` in
    a whole pass are skipped. The neuron order, head order and `ref` were
    chosen from the public samples; they only affect speed.
  - **Constant attention mask (pass 7).** The mask chain ends in
    `MUL(·, −10000)`, whose int8 output is the same (127) for all 256
    possible inputs (TFLM's MUL arithmetic, checked offline for every input
    byte). The tool replaces that MUL's output by a constant tensor and
    removes the ops that only fed it (CAST, SUB, QUANTIZE, RESHAPE). The
    model's mask input is still there and still written by the runner, but
    no op reads it; the outputs are unchanged for any mask.
  - **Identity slice (pass 8).** After the [CLS] pass the last encoder
    output already has one row, so the classifier's STRIDED_SLICE copies it
    unchanged; the pooler FC reads it directly and the slice is removed.
  - **FULLY_CONNECTEDs on one input back to back (pass 10).** In the two
    non-uniform attention layers the Q, K and V projections read the same
    LayerNorm output, but V's FC ran after Q·Kᵀ and the score chain. The
    tool moves it right after the K projection. Only the execution order
    (and so the arena's tensor placement) changes: the moved FC's inputs
    (that LayerNorm output and its constant weights and bias) exist before
    its new position, and its output is read only after its old one. The
    GEMM driver (`npu.cc`) then skips reading X again (`X_KEEP`) when a GEMM
    has the same X address, row stride, M and K as the last GEMM that read
    X into the same X bank region (or the last LayerNorm or GEMM launch that
    wrote its output there), and
    nothing that may have written memory ran in between (a CPU
    kernel, a declared CPU store, any other NPU op, or a GEMM whose output
    overlaps its X).
  - All fused ops get the parameters of the ops they replace from
    `op_params.{h,cc}`, which calls the same TFLM functions as the stock
    kernels (SQUARED_DIFFERENCE and RSQRT share that code with their stock
    kernels).
  - The rewritten model has 65 ops instead of 358, and its tensor buffers
    are 16-byte aligned (the converter's were 4-byte aligned).
  - Check: `tools/host_sim` with `-r N` runs N random inputs (random token
    ids; masks with a leading run of 1s or random 0/1). The original and the
    rewritten model give byte-identical outputs on 200 such inputs.
- **Clock:** 105 MHz (`PLATFORM_CLOCK_HZ` in `platform_config.h`; the block
  design's clock-wizard values were regenerated by the unchanged
  `build_SoC.tcl`). `build_SoC.tcl` and the `.xdc` files are unchanged.
  The "for N MHz" items below name the clock at which each timing fix was
  added. The committed block design files still show the 80 MHz values of
  an earlier build; `build_SoC.tcl` sets the clock wizard from
  `PLATFORM_CLOCK_HZ` at build time (the timing report shows a 9.524 ns,
  105 MHz CPU clock).
- **CPU changes for 105 MHz (timing only, same instruction behavior):**
  - `IterDivider.v` (new, instantiated in `MUL_DIV_top.v` in place of
    `SRTDivider.v`): a radix-2 restoring divider, one quotient bit per
    cycle, 36 cycles per divide (the SRT divider took 22, or 40 with the
    pipelining 105 MHz needed), with about 4 K fewer LUTs and flip-flops,
    which eases routing around the NPU. The results are the same (checked in
    simulation against the RISC-V definition of DIV / DIVU / REM / REMU on
    2,002,048 random and edge operand pairs). This model's per-element code
    has no divides.
  - `Exec.v` / `Backend_top.v`: the EX redirect PC is stored as its parts
    (branch target, pc+4, taken) and selected in the next cycle.
  - `RAS.v` / `Backend_top.v`: the return-address redirect of a `jalr`
    return is sent once, in the cycle the return enters ID, instead of
    being held through the stall logic. EX still checks every `jalr`
    target.
  - `dcache_pro.v`: the state machine is one-hot; the write-back state
    uses the registered replacement way (`lru_q`).
  - `lsu_queue.v`: the load queue's pointers and count are 8 bits, and its
    empty / full flags are registers (they were 32-bit compares on the EX
    forwarding path).
  - `CPU.v` / `NPU.v`: the local reset registers have `max_fanout = 100`
    (was 300).
  - `dcache_pro.v` / `tag_block18b.v` / `way_32Bx512.v`: the next-state logic
    is written as one-hot equations in which the tag compare enters last, and
    each half of the tag RAM has its own comparator. Checked against the
    previous D-cache in lock step on 100 million random cycles
    (`tools/hw_sim/dcache_eq`): same outputs in every cycle.
  - `MEM.v`: the sign bit of a byte / half-word load joins in the last LUT of
    the load path (same result, checked on 20 million random inputs).
- **NPU changes for 105 MHz:**
  - `NPU.v`: a CPU command is registered once inside the NPU before it
    writes the NPU registers or starts an engine. `NPU_done` of a launch
    still comes in the same cycle; register writes and status reads answer
    one cycle later. A register write (funct3 0) returns
    `rs1 + rs2 + funct7`, the course stub's scalar compute, so the lab menu
    test `a` ("NPU Scalar Compute", 100 + 200 + 5 = 305) passes; the driver
    ignores the value.
  - `npu_gemm.v`: the read data is registered on entry, the packer's output
    column is chosen by the merge step, and for Q·Kᵀ (W not transposed) X
    is loaded before W so each W group starts as soon as it arrives.
  - `npu_rowop.v`: the reciprocal (RECIP) of the next softmax row is
    computed while this row's outputs (OUT) are written; the two share
    lane 0's multiplier cycle by cycle, and each output entry carries its
    row's max, scale and shift. Same arithmetic; ATTN_PRE's softmax takes
    about 26% fewer cycles.
- **CPU changes for 100 MHz, second set (timing only, same instruction
  behavior):**
  - `Backend_top.v` / `Exec.v`: EX's clear no longer depends on the branch
    compare (`redirect_flush`). The wrong-path instruction that enters EX
    on a redirect cycle is turned into a bubble in the next cycle by
    `kill_i` (a register: the redirect of the previous cycle), before it
    starts any unit, writes back or redirects. Same cycle count.
  - `Exec.v` / `Backend_top.v`: each ALU operand is one 4:1 mux (WB,
    register file, MEM, pc or immediate) with its select formed in ID.
  - `npu_gemm.v`: the `pb_free` flag is a register (it can only become true
    one cycle later, which is safe).
- **CPU changes for 100 MHz (same instruction behavior):**
  - `Backend_top.v` / `PipelineCtrl.v`: a branch mispredict or `fence.i`
    reaches the frontend one cycle later, from registers (+1 cycle per EX
    redirect, about 0.5% more cycles in total). On the redirect cycle EX
    takes a bubble; on the next cycle ID and EX both drop the wrong-path
    instruction, so `redirect_flush` no longer drives ID's ~100 registers.
    The BTB is also trained one cycle later from registered copies.
  - `RAS.v`: the stack moves when ID's instruction is admitted (EX enable,
    not blocked); a move made by a wrong-path instruction on a redirect
    cycle is undone on the next cycle (`undo` puts the stack pointer back).
    The RAS is only a hint: EX checks every `jalr` target.
  - `Exec.v`: a bubble clears only EX's valid and control bits; the wide
    data registers (pc, instruction, operands, immediate, targets) keep
    their old value, and every use of them is gated by those bits.
  - `Backend_top.v`: whether the instruction in ID is a memory operation is
    predecoded from the opcode before the ID register. LOAD, STORE and
    MISC-MEM count; plain `fence` and reserved encodings now also wait for
    an in-flight memory access (only a stall, never a different result).
  - `ALU.v`: shifts take the amount straight from the operand; ADD/SUB is
    one adder with the subtract's +1 as carry-in.
  - `dcache_pro.v` / `way_32Bx512.v` / `data_block32B.v`: the load word is
    picked from both ways' whole lines by one mux on the registered word
    offset. A store writes the way it matched without also waiting for the
    other way's tag compare. The NPU line invalidation (`COH`) compares the
    tags in one cycle and clears valid/dirty in the next (`COH_WR`).
  - `icache_plus.v` / `way_32Bx256.v` (I-cache): tag and valid are read
    through a register, like the data BRAM, so all three describe the
    previous cycle's index (the cache already waited for that). A refill
    writes the valid bit in the same cycle as tag and data.
- **NPU change for 100 MHz:** `npu_rowop.v` computes the row-word max of all
  four bytes and of the last word's valid bytes in parallel and picks one.
- **CPU changes that keep the clock with the larger NPU** (same instruction
  behavior):
  - `Exec.v`: EX's registered forwarding select is not cleared on a bubble
    (like the data registers, a bubble never uses it).
  - `MEM.v` / `Backend_top.v`: the fast-path load result is assembled from
    byte / sign selects decoded from the held mask and ctrl, and WB's result
    input is selected by registered state (access in flight or not) instead
    of the completion strobe; WB only writes on the completion cycle anyway.
- **Two GEMM channels per DSP** (`npu_gemm.v`, `npu_ram.v`): when the
  weights have zero point 0 and are not transposed (every
  FULLY_CONNECTED), each of the 200 DSPs computes two output channels. Its
  pre-adder forms `w_a·2^16 + w_b`, so the accumulator holds
  `HI·2^16 + LO` with `HI = Σ w_a·x` and `LO = Σ w_b·x`. Since
  `|w_b·x| ≤ 128·255 < 2^15`, every carry or borrow out of the low 16 bits
  flips bit 15 against the product's sign; a 12-bit counter per DSP counts
  them, and `LO = c·2^16 + p[15:0]`, `HI = p[43:16] − c` exactly. Results
  are the same integers as before for any input; other GEMMs (attention
  BMMs) keep one channel per DSP. FULLY_CONNECTED takes about half the
  cycles (board: 125×512×512 from 181.9 K to 101.1 K cycles). CPU changes
  that keep 100 MHz with it (timing only, same instruction behavior, same
  cycle count):
  - `dcache_pro.v` / `way_32Bx512.v` / `lru_1b.v` / `DistributedRAM.v`
    (D-cache): the valid / dirty / LRU updates of the IDLE state (flush,
    invalidate, a store hit's dirty bit, the LRU bit on a hit) are written
    one cycle later from registers, through LUT RAMs with separate read and
    write addresses (`DistributedRAM_DP`). If the next cycle reads the same
    set, it gets the pending value through a bypass. The other states,
    whose writes never fall in that cycle, write as before.
  - `Exec.v`: the destination register number `reg_rd` is not cleared on a
    bubble. Every use of it is gated by a control bit that a bubble does
    clear (register write / memory read enables).
- **D-cache cleared at reset** (`dcache_pro.v`, state `INIT`): the valid and
  dirty bits are LUT RAMs without a reset, so after the UART (DTR) reset of a
  second `make run` they still held the previous program's lines, and the
  boot ROM's `fence.i` wrote those dirty lines back over the image just
  uploaded by JTAG (crash right after "Samples: 5"). After reset the cache
  now walks its 512 sets once (512 cycles, before the first fetch reaches
  memory) and clears valid and dirty of both ways without writing anything
  back. Instruction behavior is unchanged.
- **CPU changes for 95 MHz (timing only, same instruction behavior):**
  - `DSP_Multiplier.v`: the operands are registered before the DSP
    multiply, so MUL/MULH/MULHSU/MULHU take one more cycle. Results are
    unchanged.
  - `data_block32B.v` (D-cache data RAM): a store hit writes the RAM one
    cycle later, from registered address, mask and data. A load right
    after the store still sees the new bytes through the RAM's
    read-during-write bypass. A line refill write goes in the same cycle as
    before.
  - `dcache_pro.v`: the replacement way (`lru`) used by refill and
    write-back states is a registered copy; it was set in an earlier state,
    so the value is the same.
  - `PipelineCtrl.v`: the instruction-request signal no longer waits for
    the redirect flush; the queues already drop anything fetched in that
    cycle (flush wins over pop).
  - `dcache_pro.v` (added with a larger NPU):
    `data_vld` (the registered `dcache_data_vld_o`) and the `ns == IDLE`
    term that sets `idx_cpu_w0/w1` are written as state and request terms
    combined with the tag compare results at the end, instead of going
    through the next-state logic. Both are the same Boolean functions as
    before (checked by enumerating every state and input combination).
- **CPU changes for 90 MHz (timing only, same instruction behavior):**
  - `SDPBRAMD.v` (D-cache data RAM): the read-during-write bypass registers
    the address match and the write enable separately and ANDs them after
    the flops (`extract_reset = "no"` keeps the late write enable off the
    flop's set pin). Same output in every cycle.
  - `Exec.v` / `Backend_top.v`: the branch / JAL / JALR target comes from
    its own adder (`(rs1 or pc) + imm`, the same sum the ALU's ADD gives
    for these instructions) instead of the ALU output, so the redirect PC
    does not wait for the ALU's operation select.
- **CPU changes for 85 MHz (same instruction behavior):**
  - `PipelineCtrl.v` / `Backend_top.v` / `MEM.v`: a second memory
    instruction is no longer admitted while the previous one is still in
    flight, even when that one is a known D-cache hit. The removed shortcut
    put the D-cache tag compare in front of the instruction-queue clock
    enables. Cost: about 0.5% more cycles. The RAS now uses `EX_clear`
    directly (its separate, more conservative clear is the same signal now;
    changed again at 100 MHz, see above).
  - `dcache_pro.v` / `MEM.v` / `Backend_top.v`: in IDLE the RAM index is
    picked from MEM's two address sources (`idx_fast_i`: the EX/MEM
    register, `idx_slow_i`: the MMU path) by a per-way register holding
    MEM's next-cycle select (`idx_fast_nx_o`, built from the same update
    rules as MEM's own registers). One LUT of registers instead of MEM's
    address mux followed by the cache's index mux.
- **CPU changes for 80 MHz (timing only, same instruction behavior):**
  - `CPU.v`: the core gets a local reset (asserted asynchronously, released
    two cycles later, fanout-limited copies) instead of the board reset
    directly. `NPU.v` does the same for the NPU.
  - `RAS.v`: the return-address stack entry is written on every call, without
    `fire` in the write enable. The stack pointer still moves only on `fire`.
  - `data_block32B.v`: the RAM write data is selected by `mem_wr` alone
    (refill vs store). `dcache_pro.v`: the way of `cpu_data_o` is selected by
    a register (`data_o_sel`), because the data is only used one cycle after
    the lookup.
  - `Exec.v`: the branch unit reads the forwarded operands of the current
    cycle (`current_fwd_data1/2`). A branch resolves only in its first EX
    cycle, where these are the same values.
  - `Exec.v` / `ForwardUnit.v` / `EX_MEM_Reg.v` / `Writeback.v` /
    `Backend_top.v`: the forwarding select is computed one cycle early, from
    ID's rs1/rs2 and what MEM / WB will hold after the clock edge
    (`rd_next_o`, `fwd_en_next_o`, the same update rule as the pipeline
    registers), and registered with the instruction. In the instruction's
    first EX cycle it equals the old select; later cycles use the held
    operands, as before.
  - `icache_plus.v`: the instruction output register loads in every IDLE
    cycle instead of only on a hit. It is only read with `icache_vld_o`,
    which is set by that same hit, so the extra loads are never seen.
- **CPU changes for 75 MHz (timing only, same behavior):**
  - `dcache_pro.v`: the tag/valid/dirty/LRU RAM index is selected by
    registers set from the next state (`idx_cpu_w0/w1`, `idx_alt`) instead of
    a decode of the current state. The selected index is the same in every
    state that reads or writes the RAMs.
  - `lB_queue.v`: the queue entries are written on a push even in a flush
    cycle. The flush resets the pointers and count on the same edge, so that
    entry is never read.
- **CPU changes for 70 MHz (timing only, same behavior):**
  - `MEM.v` / `Backend_top.v`: the D-cache fast-path test is a register
    captured alongside `EX_MEM_Reg`, so it no longer sits between EX/MEM and
    the D-cache tag lookup.
  - `RAS.v` / `PipelineCtrl.v` / `Backend_top.v`: `redirect_valid_o` is
    computed as `redirect_flush | (ras_hint & ~ras_block)`, the same function
    as before, without routing the branch compare back through the RAS clear.
  - `lB_queue.v`: the instruction queue accepts on `~full` only. `Inst_buf`
    stops fetching two entries before full, so the queue is never full and
    the old `| pop` term was never used.
- **CPU change (timing only):** `Register.v` now writes the register file on
  the rising edge, with a write-through bypass, instead of the falling edge.
  The behavior is the same, and the half-cycle timing paths are gone.
- **Hardware cache coherence (block design + CPU D-cache):** the block design
  has three extra **non-AXI** wires from the NPU to the CPU
  (`coh_req_o`, `coh_line_o[26:0]`, `coh_ack_i`). Before the NPU's AXI
  writer writes a 32-byte line, it asks the D-cache (`dcache_pro.v`, new
  one-cycle `COH` state, taken only when the cache is idle) to invalidate
  that line. No AXI interface, master/slave count, memory map or clock was
  changed. Invalidations are accepted while the CPU runs, not only while
  it waits for the NPU: `Backend_top.v` passes a request to the D-cache
  only when no memory access is in flight, and `MEM.v` holds a newly
  dispatched access during the two cycles the D-cache can spend in
  `COH` / `COH_WR` (`x_coh_dly`). In the `.xci` files of the two module-reference cells, Vivado
  also changed the AXI-Lite parameters' `value_permission` attribute
  (`bd_and_user` → `bd`). It did this by itself when the cells were
  refreshed, and every parameter value is the same as before.
- **CPU / NPU overlap (deferred NPU wait):** `npu.cc` can return from an
  NPU launch right after START (`npu_defer_next()`) and wait for the op only
  before the next NPU register write or CPU access that needs it
  (`npu_sync()`). Deferred: the last launch of each FULLY_CONNECTED,
  HEAD_BMM, UNIFORM_ATTN and ATTN_PRE, and LayerNorm's launches (while the
  fused first launch runs, the CPU builds the next launch and fills in only
  its row count after the wait). The interpreter loop
  (`tflm_patches/.../micro_graph.cc`) calls `npu_node_begin()` before each
  node, which waits unless the node is one of ours that waits by itself,
  and `npu_sync()` at the end of `Invoke()`, so every NPU op finishes inside
  the measured `Invoke()`. While an op is pending the CPU does not read or
  write its output lines (ATTN_PRE waits first if the mask shares a line
  with the pending output, `npu_sync_if_touches()`); the NPU invalidates
  those lines in the D-cache before it writes them (above).
- **Software memory layout:** `Platform/sw/runtime/linker.ld` makes these
  changes:
  - It places `.sdata/.sbss/.srodata` inside `.data/.bss`, so small static
    variables are zero-initialized correctly.
  - It places the code that runs for every node at the start of `.text`.
    That code is the NPU driver, the interpreter loop and the kernels this
    model uses.
  - It puts `.rodata` and `.bss` at fixed addresses, with the tensor arena
    first.

  This removes I-cache conflicts and layout-dependent timing. The hardware
  memory map is unchanged.
- **Prepare-time work:** all tables are built in the kernels' Prepare, not
  during `Invoke`. Each one comes from the same arithmetic as the stock or
  NPU path, so results are bit-identical for any input.
  - The int8 RSQRT and TANH kernels (`tflm_patches/.../elementwise.cc`,
    `tanh.cc`) build a 256-entry output table by running the stock
    computation on every possible input byte. Eval then looks results up.
  - `AAML_LAYER_NORM` builds the LayerNorm engine's constants and tables, and
    SOFTMAX the NPU's exp tables, for their quantization parameters.
  - The int8 MEAN over the last axis (`tflm_patches/.../reduce_common.cc`,
    `project/fast_reduce.cc`) tabulates its float tail
    `round(sum/inner*scale+bias)+zp`. The output is a non-decreasing step
    function of the row sum, so 255 thresholds describe it completely. They
    are found by evaluating the stock expression. When they span at most 2048
    consecutive sums, as in this model, Prepare also expands them into a
    byte table indexed by the clamped sum. Eval then does one load per row;
    otherwise it does an 8-step binary search. The host simulation checks
    both against the stock expression for every possible row sum.
- **Design notes:** see [`docs/NPU_DESIGN.md`](docs/NPU_DESIGN.md).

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
| 5 | 2026-12-09 | exp/clock70 → main | 70 MHz. CPU: `lB_queue` accepts on `~full` only; D-cache fast-path test registered next to `EX_MEM_Reg`; RAS term ORed into `redirect_valid_o` without the `redirect_flush` loop. NPU: `max_fanout` on GEMM `d4`/X-bank write port, ROWOP `NW-1` register, EWISE LUT write registered. | 180,974,065 (2585 ms) | 70 MHz | +0.234 ns | Kept: 5/5 PASS, −8.0% in ms. Same software as round 4b. |
| 6 | 2026-12-09 | exp/model-fold → main | Offline model rewrite (`tools/model_rewrite`): 32 RESHAPEs folded into the adjacent TRANSPOSEs; the 16 attention BATCH_MATMULs and their `[0,2,1,3]` TRANSPOSEs become the custom op `AAML_HEAD_BMM` (per-head GEMMs on column blocks via row strides). 358 → 294 ops. | 157,581,232 (2251 ms) | 70 MHz | +0.234 ns (same bitstream) | Kept: 5/5 PASS, −12.9%. Per sample 36.2 M → 31.5 M. |
| 7 | 2026-12-09 | exp/attn-fuse → main | Cache tracking: the CPU kernels for MEAN (fast path) and RSQRT declare their only stores (`npu_note_cpu_write`), so they no longer bump the clean epoch. Inputs the NPU already cleaned (LayerNorm `x`) are not cleaned again. | 154,852,931 (2212 ms) | 70 MHz | +0.234 ns (same bitstream) | Kept: 5/5 PASS, −1.7%. |
| 8 | 2026-12-09 | exp/attn-pre-cls → main | Model rewrite passes 3–4. `AAML_ATTN_PRE`: the score chain `MUL(0.125) → ADD(mask) → ADD(c2)` is one EWISE table lookup when the mask is uniform (8 layers). [CLS] row only: the 25 row-wise ops of the last layer after P·V run on row 0. 358 → 280 ops. | 137,593,180 (1965 ms) | 70 MHz | +0.234 ns (same bitstream) | Kept: 5/5 PASS, −11.2%. Host simulation: identical to the stock model on 200 random inputs. |
| 8u | 2026-12-09 | exp/uniform-attn | Round 8 plus `AAML_UNIFORM_ATTN` in 6 of 8 layers (see notes). The Q/K projections, Q·Kᵀ and the softmax are replaced by one softmax row and one p·V row. 249 ops. | 109,514,768 (1564 ms) | 70 MHz | +0.234 ns (same bitstream) | 5/5 PASS, −20% vs round 8. Not merged at the time (it removes the Q/K projections, so it waited for the user's decision); approved and merged as round 12. |
| 9 | 2026-12-09 | exp/mean-tail → main | MEAN tail as a threshold table built in Prepare: 255 step positions of `round(sum/inner*scale+bias)+zp`, then an 8-step binary search per row. Also: tools cleanup (model rewrite tool split into files, `run_eval.sh`, `compare_models.sh`, `list_ops.py`). | 132,270,725 (1889 ms) | 70 MHz | +0.234 ns (same bitstream) | Kept: 5/5 PASS, −3.9%. Host simulation: each table checked against the float expression for every possible row sum. |
| 10 | 2026-12-09 | exp/mean-direct → main | MEAN tail: a byte table indexed by the clamped row sum (built in Prepare from the round-9 steps when they span ≤ 2048 sums). One load per row instead of an 8-step binary search. | 130,554,229 (1865 ms) | 70 MHz | +0.234 ns (same bitstream) | Kept: 5/5 PASS, −1.3%. A first run of the same code with two unused debug globals gave 1864 ms. |
| 11 | 2026-12-09 | exp/gather-npu → main | Embedding GATHER (int8 rows of the constant [30522, 512] table) as one identity EWISE copy per row; launches after the first set `NPU_EW_KEEP_LUT` (first software use of that hardware flag; the host NPU model now honours it). | 129,326,081 (1847 ms) | 70 MHz | +0.234 ns (same bitstream) | Kept: 5/5 PASS, −1.0% (−0.245 M per sample; the CPU copy was bound by cache misses). Out-of-range ids or non-constant tables use the stock code. |
| 12 | 2026-12-09 | exp/uniform-merge → main | Round 8u on top of round 11 (user approved). The uniform pass is on by default in the model rewrite tool (`--no-uniform` turns it off). Readability: the MUL/ADD parameter code shared by `attn_pre.cc` and `uniform_attn.cc` moved to `op_params.{h,cc}`. 249 ops. | 102,416,636 (1463 ms) | 70 MHz | +0.234 ns (same bitstream) | Kept: 5/5 PASS, −20.8%. Host simulation: identical to the stock model on 200 random inputs. |
| 13 | 2026-12-09 | exp/clock75 → main | 75 MHz. ROWOP row max in two pipeline stages; D-cache RAM index selected by registers set from the next state (one select copy per way); instruction-queue entries written without the flush in their enable. All timing-only (see notes). | 104,791,626 (1397 ms) | 75 MHz | +0.171 ns (new bitstream `out_v7_75.bit`) | Kept: 5/5 PASS, −4.5% in ms (+2.3% cycles: DDR latency is fixed in ns). RTL testbench `tools/hw_sim` passes. First build at 75 MHz met timing. |
| 14 | 2026-12-09 | exp/clock80 → main | 80 MHz. CPU: local reset trees (CPU and NPU); SRT divider output registered; RAS stack written without `fire`; D-cache data input selected by `mem_wr` only and the way select of `cpu_data_o` registered; branch unit reads the forwarded operands of the current cycle. See notes. | 105,788,759 (1322 ms) | 80 MHz | +0.045 ns (new bitstream `out_v8_80.bit`) | Kept: 5/5 PASS, −5.4% in ms (+1.0% cycles). First build at 80 MHz: −0.807 ns; second build met timing. |
| 15 | 2026-12-10 | exp/ln-fuse → main | Model rewrite pass 5: each LayerNorm (10 ops) → `AAML_LAYER_NORM` (`layer_norm.cc`), same steps with the stock arithmetic; ADD(v, eps) → RSQRT as one Prepare-time table. SQUARED_DIFFERENCE parameters and the RSQRT table code shared with the stock kernels via `op_params`. 249 → 96 ops. | 102,316,516 (1278 ms) | 80 MHz | +0.045 ns (same bitstream `out_v8_80.bit`) | Kept: 5/5 PASS, −3.3%. Host simulation: identical to the stock model on 200 random inputs. |
| 16 | 2026-12-10 | exp/wr-coalesce80 → main | NPU write engine merges aligned 8-byte segments of one 32-byte line into one burst (≤ 8 beats); FIFO entries hold a line; `seg_space` counts the merge buffer. CPU: EX forwarding select computed in ID from the next MEM / WB state and registered; I-cache output register loads in every IDLE cycle. | 98,854,893 (1235 ms) | 80 MHz | +0.337 ns | Kept: 5/5 PASS, −3.4% (main 1278 ms). Earlier: 75 MHz alone 1360 ms vs 1397 ms (+0.011 ns); 80 MHz without the forwarding change −0.267 / −0.494 ns. |
| 17 | 2026-12-10 | exp/ln-dedup → main | EWISE B row table (flag 5, table address in reg 9): B row r read from T[r]. LayerNorm computes `r·γ` once per distinct `r` and `m·r·γ`, `β − m·r·γ` once per distinct (`m`, `r`); `x·rg` and `xs + t` read those rows through the table. Driver: `npu_binary_rows_int8()`, `npu_binary_supported()`; EWISE register writes and op setup shared. | 95,087,362 (1188 ms) | 80 MHz | +0.248 ns | Kept: 5/5 PASS, −3.8% (main 1235 ms). Host sim identical on 200 random inputs; NPU testbench (6 new table cases, STALL 0/1) passes. |
| 18 | 2026-12-10 | exp/ln-cpu → main | LayerNorm row dedup: the r → index and (m, r) → pair lookup tables are static and kept between calls; an entry is valid only if it carries the current call's 16-bit stamp. No 1.5 KB stack clear per call, and the tables stay in the D-cache. | 94,899,534 (1186 ms) | 80 MHz | +0.248 ns (same bitstream `out_v10_80.bit`) | Kept: 5/5 PASS, −0.2% (main 1188 ms). The dedup step was ~12.6 K cycles per LayerNorm (see notes). |
| 19 | 2026-12-10 | exp/clock85 → main | 85 MHz. CPU: D-cache RAM index taken directly from MEM's two address registers by a per-way registered select; no second memory instruction admitted behind an in-flight one (the confirmed-hit shortcut put the tag compare on the instruction-queue enables); RAS uses `EX_clear`. | 95,405,955 (1122 ms) | 85 MHz | +0.045 ns (`out_v11_85.bit`) | Kept: 5/5 PASS, −5.4% (main 1186 ms; +0.5% cycles). Builds a/b/c: −0.212, −0.188, +0.205 ns (see notes). |
| 20 | 2026-12-10 | exp/clock90 → main | 90 MHz. CPU: D-cache data RAM read-during-write bypass registers address match and write enable separately (`extract_reset = "no"`); branch / JAL / JALR target from a dedicated adder instead of the ALU output. README states the custom model and memory layout explicitly. | 95,562,040 (1061 ms) | 90 MHz | +0.119 ns (`out_v12_90.bit`) | Kept: 5/5 PASS, −5.4% (main 1122 ms). Builds a/b: −0.164 ns (see notes). |
| 21 | 2026-12-10 | exp/clock95 → main | 95 MHz. CPU: two-stage multiplier (+1 cycle per MUL); `req_inst` without the redirect term; refill/write-back states use a registered LRU bit; D-cache store hits write the data RAM one cycle later from registered copies. Dev tool: `run_board.py` warm runs write back the D-cache first. | 95,789,010 (1008 ms) | 95 MHz | +0.023 ns (`out_v13_95.bit`) | Kept: 5/5 PASS, −5.0% (main 1061 ms; +0.24% cycles). Builds a/b/c: −0.425, −0.233, −0.428 ns (see notes). |
| 22 | 2026-12-10 | exp/clock100 → main | 100 MHz. CPU: EX redirect, `fence.i` invalidate and BTB training reach the frontend one cycle later from registers (+1 cycle per mispredict); ID and EX drop the wrong path on the next cycle; EX bubbles clear only control bits; RAS undoes wrong-path moves; I-cache tag/valid read through a register; D-cache `COH` in two cycles; smaller ALU / divider / D-cache / ROWOP fixes. | 96,245,415 (962 ms) | 100 MHz | +0.079 ns (`out_v14_100.bit`) | Kept: 5/5 PASS, −4.6% (main 1008 ms; +0.48% cycles). Builds a–h: −0.753 … −0.031 ns (see notes). |
| 23 | 2026-12-10 | exp/ewise4 → main | 4-lane EWISE (one buffer word of A and B per cycle, LUTs in block RAM, 236 DSPs). CPU timing to keep 100 MHz: forwarding select not cleared on a bubble; fast-path load result with early-decoded byte/sign selects and a WB result mux on registered state. | 95,051,498 (950 ms) | 100 MHz | +0.022 ns (`out_v15_100.bit`) | Kept: 5/5 PASS, −1.2% (main 962 ms). Builds a–d: −0.283 … −0.175 ns (see notes). |
| 24 | 2026-12-10 | exp/ewblock | EWISE B block mode (flag 64: B loaded once into a 64 KB buffer, rows picked by the row table) and a 32-entry NPU write FIFO. | 95,180,313 (951 ms) | 100 MHz | +0.107 ns | Not merged: no faster than main (950 ms). Board bench in the notes. |
| 25 | 2026-12-11 | exp/ewsum → main | GEMM packed mode: two output channels per DSP for every FULLY_CONNECTED (`w_off = 0`, W not transposed): DSP48E1 pre-adder `w_a·2^16 + w_b`, per-DSP wrap counter recovers both sums exactly; 16 W banks, two segments per row. | 66,643,679 (666 ms) | 100 MHz | +0.115 ns clean clone (`out_v17_100.bit`) | Kept: 5/5 PASS, −29.9% (main 950 ms). hw_sim incl. 7 new packed / extreme-value cases, both stall modes; CPU stress test matched. Packed GEMM alone: +0.182 ns dev tree but −0.428 ns clean clone, fixed by a late D-cache metadata write and EX `reg_rd` (see notes). |
| 26 | 2026-12-11 | exp/wrburst | NPU writes as multi-line AXI bursts (up to 4 lines per AW). | — | 100 MHz | −0.135 ns | Not merged: write-only EWISE bench unchanged (26.1 K cycles per 64 KB), and timing failed. |
| 27 | 2026-12-11 | exp/ewrowsum → main | EWISE row sums (flags 64/128): the int8 outputs of each row are summed into an int32 written to `X_OFF + 4r`, optionally without writing Y. LayerNorm gets `Σ_c SQD(x, m)` directly: sq is no longer written and read back by ROWSUM. hw_sim now runs every generated case (it stopped at 24 of 37). | 64,329,859 (643 ms) | 100 MHz | +0.188 ns clean clone (`out_v18_100.bit`) | Kept: 5/5 PASS, −3.5% (main 666 ms). hw_sim 44/44 both stall modes; host sim identical on 100 random inputs. Merged to main together with rounds 28/29. |
| 28 | 2026-12-11 | exp/dcinit | D-cache valid / dirty cleared by a 512-cycle walk after reset: a second `make run` without `make prog` crashed (main too), because stale dirty lines survived the UART reset and the boot ROM's `fence.i` wrote them over the new image. | 64,329,859 (643 ms) | 100 MHz | +0.031 ns clean clone (`out_v19_100.bit`) | Kept: repeated runs A, A, B (other data), A all 5/5 PASS on one programming (main crashes on the second run). Unit test of the walk (iverilog). |
| 29 | 2026-12-11 | exp/safe95 → main | Clock 95 MHz (`platform_config.h`) for timing margin, user's decision: the basic score comes first. | 64,105,941 (674 ms) | 95 MHz | +0.267 ns clean clone (`out_v20_95.bit`) | Kept (user's decision, although slower than 666 ms): 5/5 PASS; repeated runs A, A, B, A all 5/5 PASS on one programming; CPU stress test matched; spec check clean. Rounds 27–29 merged together. |
| 30 | 2026-12-12 | exp/add-ln | Model rewrite pass 6: the residual ADD in front of each of the 17 LayerNorms is folded into `AAML_LAYER_NORM` (version 2, inputs a, b, γ, β, eps). The ADD runs on EWISE with `NPU_EW_ROW_SUMS`, so it writes x and its row sums in one pass and the separate x row-sum pass is gone (`npu_binary_int8_row_sums()`). `layer_norm.o` added to the linker hot list. Step timing now behind its own `STEP_PROFILE` flag. 96 → 79 ops. | 62,417,476 (657 ms) | 95 MHz | +0.267 ns (same bitstream, no RTL change) | 5/5 PASS, −2.5% (main 674 ms; 675 ms re-measured the same day). Host sim identical on 100 random inputs, CPU fallback identical too. Kept: merged to main (8ec3031). |
| 31 | 2026-12-12 | exp/sw-overhead → main | Software overhead: model rewrite pass 7 folds the attention mask's `MUL(·, −10000)` (int8 output 127 for all 256 inputs) into a constant and removes the mask chain (CAST, SUB, QUANTIZE, RESHAPE, MUL); `AAML_UNIFORM_ATTN` computes its softmax row in Prepare when the mask is constant; GATHER in one EWISE launch (B row table); LayerNorm's seven EWISE launches set up in Prepare (`npu_binary_plan()` / `npu_binary_setup()`), shift instead of multiply in the dedup. 79 → 74 ops. | 60,348,210 (635 ms) | 95 MHz | +0.267 ns (same bitstream, no RTL change) | 5/5 PASS, −3.3% (main 657 ms). Host sim identical on 100 random inputs. |
| 32 | 2026-12-12 | exp/sw-overhead → main | Model rewrite pass 8 removes the identity STRIDED_SLICE in front of the pooler FC (74 → 73 ops); `AAML_ATTN_PRE` builds its table in Prepare when the mask is constant (it was built in the first sample's Invoke); LayerNorm looks up r straight from the SQD row sum (MEAN tail composed with RSQRT in Prepare) inside the dedup loop. | 60,087,169 (632 ms) | 95 MHz | +0.267 ns (same bitstream, no RTL change) | 5/5 PASS, −0.4% vs round 31 (635 ms), −3.8% vs main (657 ms). Host sim identical on 100 random inputs. |
| 33 | 2026-12-12 | exp/rowop-remap → main | ROWOP input remap (flag 5): a registered stage after the read data maps every row byte through a 256-byte table G (after E and S in the LUT read) before the row max and the buffer. `AAML_ATTN_PRE` version 2 (model rewrite pass 9) folds the SOFTMAX after it: one ROWOP softmax with the chain table as G, so the chain output is never stored. 73 → 71 ops. | 59,079,876 (621 ms) | 95 MHz | +0.153 ns fresh clone (WHS +0.008 ns) | 5/5 PASS, −1.7% vs round 32 (632 ms), −5.5% vs main (657 ms). hw_sim 49/49 (STALL 0 and 1), host sim identical on 100 random inputs, CPU fallback identical, RERUN_OK. |
| 34 | 2026-12-12 | exp/ewise-once → main | EWISE: an input with row stride 0 (A, or B without the row table) is requested once and kept in buffer slot 0 instead of being read again for every row. | 58,719,485 (618 ms) | 95 MHz | +0.155 ns fresh clone (WHS +0.007 ns) | 5/5 PASS, −0.6% vs round 33 (621 ms). hw_sim 55/55 (STALL 0 and 1). Software unchanged. |
| 35 | 2026-12-12 | exp/ln-fuse → main | EWISE fused LayerNorm mode (flags[8]): one launch computes x = ADD(a, b) (written, and kept on chip), m by a binary search over MEAN's step table, and the SQD row sums through the same lanes with a second requant set; each row writes {m, SQD row sum}. LayerNorm's x row sums, CPU MEAN tail and SQD pass are gone. | 57,355,621 (603 ms) | 95 MHz | +0.245 ns fresh clone (WHS +0.017 ns) | 5/5 PASS, −2.3% vs round 34 (618 ms), −8.2% vs main. hw_sim 64/64 (STALL 0 and 1), host sim identical on 100 inputs (fused, and with `-DNPU_DISABLE_LN_FUSE`). |
| 36 | 2026-12-12 | exp/ln-fuse2 → main | Fused LayerNorm mode: the SQD row r − 1 is issued quad by quad interleaved with ADD row r (two element counters, two row accumulators, alternating priority), so the writes of x are spread instead of bursting. | 56,646,415 (596 ms) | 95 MHz | +0.093 ns fresh clone (WHS +0.010 ns) | 5/5 PASS, −1.2% vs round 35 (603 ms), −9.3% vs main. hw_sim 64/64 (STALL 0 and 1). Software unchanged. Small slack (worst paths: D-cache `idx_cpu_w1` → `dcache_data_vld_o`, NPU read data fanout; not changed logic). |
| 37 | 2026-12-12 | exp/brow-reuse → main | EWISE B row table: a row whose table entry equals the previous row's is not loaded again; it reads the buffer slot of that load (a 4-entry FIFO gives each row its load). Helps LayerNorm `x · rg` (rows of one r are often adjacent) and GATHER. | 56,166,338 (591 ms) | 95 MHz | +0.064 ns fresh clone (WHS +0.006 ns) | 5/5 PASS, −0.8% vs round 36 (596 ms), −10.0% vs main. hw_sim 69/69 (STALL 0 and 1). Software unchanged. Small slack (worst: CPU EX_MEM → EX compare, GEMM xv fanout; not changed logic). |
| 38 | 2026-12-12 | exp/ln-chain → main | EWISE chain mode (flags[9]): LayerNorm `xs = x · rg` and `y = xs + t` in one launch; xs stays in the on-chip x buffer, the t rows come through the row table (2R entries: rg rows, then t rows) on tag T into a 4-slot C buffer, and the ADD uses LA2/LB2 and the second requant set. | 54,188,560 (570 ms) | 95 MHz | **−0.008 ns** fresh clone (WHS +0.009 ns) | 5/5 PASS, −3.5% vs round 37 (591 ms), −13.2% vs main. hw_sim 79/79 (STALL 0 and 1); host sim identical on 100 inputs. **Fails timing** by 8 ps on one CPU D-cache path (`idx_alt` → `dcache_data_vld_o`, logic not changed; LUT 52,389 = 82.6%). Fixed in round 38b. |
| 38b | 2026-12-12 | exp/ln-chain-t → main | Round 38 plus timing fixes. D-cache (`dcache_pro.v`): `data_vld` and the `ns == IDLE` term for `idx_cpu_w0/w1` are rewritten with the tag compare results entering last (same functions, checked by enumeration). EWISE: one adder for the Y segment address. | 54,184,551 (570 ms) | 95 MHz | +0.240 ns fresh clone (WHS +0.004 ns) | 5/5 PASS, −3.6% vs round 37 (591 ms), −13.2% vs main (657 ms). hw_sim 79/79 (STALL 0 and 1), STRESS_MATCH, RERUN_OK (4 runs 5/5). |
| 39 | 2026-12-12 | exp/ln-qkv | GEMM `X_KEEP` (flag 4: X not read again when the previous GEMM read the same X, M and K and nothing wrote memory since) with model rewrite pass 10 (the V projection moved next to Q and K in the two non-uniform layers); EWISE chain `C_ONCE` (flag 10) and LayerNorm `t = β − m·rg` as one chained launch (ms on chip, β read once); LayerNorm dedup with one load less per row and static row tables. | 52,969,727 (557 ms) | 95 MHz | +0.151 ns fresh clone (WHS +0.007 ns) | 5/5 PASS, −2.2% vs main (570 ms). hw_sim 90/90 (STALL 0 and 1); host sim 5/5, `compare_models.sh 100` IDENTICAL (also with `-DNPU_DISABLE_LN_CHAIN_T`); RERUN_OK (4 runs, 557 ms). Merged into main 2026-12-12 (user's request). |
| 40 | 2026-12-13 | exp/xv-fanout | Timing only: each GEMM row gets its own copy of `xo` and two copies of the X value `xv` (DSPs 0–3 and 4–7), with `keep` so synthesis does not merge them. Cycle behavior unchanged. | 52,970,317 (557 ms) | 95 MHz | +0.335 ns fresh clone (WHS +0.007 ns) | 5/5 PASS, same cycles as round 39 (+590, 0.001%). hw_sim 90/90 (STALL 0 and 1); RERUN_OK. Worst path back in the CPU. Merged into main 2026-12-13 (user's request; latency unchanged, more timing margin). |
| 41 | 2026-12-13 | exp/ln-xbank | EWISE chain flag `X_BANK` (flags[11]): LayerNorm's last launch (`y = xs + t`) also writes y into the GEMM X banks in the GEMM's layout (y still goes to memory); the driver records y as the GEMM's X, so the FC after each LayerNorm (Q, V, FFN 1: 15 per inference) uses `X_KEEP`. | 51,837,369 (545 ms) | 95 MHz | +0.188 ns fresh clone (WHS +0.007 ns) | 5/5 PASS, −2.1% vs main (557 ms). hw_sim 106/106 (STALL 0 and 1); host sim 5/5, X_KEEP 10 → 25 per inference; `compare_models.sh 100` IDENTICAL (also with `-DNPU_DISABLE_LN_XBANK`); RERUN_OK (4 runs, 545 ms). Worst path in the GEMM drain, not the new path. Merged into main 2026-12-13 (user's request). |
| 42 | 2026-12-13 | exp/gemm-timing | Timing only: GEMM drain's last-group test kept in a register (`d_lastg`, set at start from N and when a group ends) instead of the `dg == NG − 1` compare in front of `do_pop`; `xv` copied per DSP (keep); `xo` to the rows in two levels (5 copies, then one per row). | 51,838,035 (545 ms) | 95 MHz | +0.353 ns fresh clone (WHS +0.006 ns) | 5/5 PASS, cycles as round 41 (+666, 0.001%); hw_sim 106/106 (STALL 0 and 1), STALL 0 cycles identical to round 41 in all 106 cases; RERUN_OK (4 runs, 545 ms). Worst path now a GEMM row's control register → DSP CEP / OPMODE. Merged into main 2026-12-13 (user's request). |
| 43 | 2026-12-13 | exp/bram-trim | BRAM only: EWISE row buffers a/b/x 1024 → 256 words and c 2048 → 512, ROWOP row buffer 1024 → 256, GEMM bias banks 2048 → 1024 each; limits EWISE / ROWOP cols ≤ 512, GEMM N ≤ 2048 (`npu.h`; larger shapes go to the CPU); `npu_copy_bytes` checks rows ≤ 4095. Built on round 42. | 51,846,665 (545 ms) | 95 MHz | +0.141 ns fresh clone (WHS +0.007 ns) | 5/5 PASS. BRAM 111.5 → 106 tiles. hw_sim 108/108 (STALL 0 and 1; round 42's RTL on the same tests gives the same cycles in all 108 cases); host sim 5/5, NPU launch counts unchanged; `compare_models.sh 100` IDENTICAL; RERUN_OK (4 runs, 545 ms). Cycles +8,630 vs round 42 come from the software (its build on round 42's bitstream: 51,848,113). WNS below the +0.25 ns target: worst path GEMM `c_waddr` → W bank 15 read address (route only, placement moved). Merged into main 2026-12-13 (user's request). |
| 44 | 2026-12-13 | exp/waddr-fanout | Timing only: GEMM W bank read address copied per bank (`wa_cp[0..15]`, keep), each loaded with `sq_wbase + sq_k[11:2]` every cycle without an enable (a W word read while `c_valid` = 0 is never used); `c_waddr` removed. Built on round 43. | 51,845,866 (545 ms) | 95 MHz | +0.297 ns fresh clone (WHS +0.008 ns) | 5/5 PASS, cycles as round 43 (−799, software layout noise). `wa_cp` → W bank +6.652 ns, into `wa_cp` +2.235 ns (round 43: `c_waddr` → bank 15 +0.141 ns); new worst path CPU `npu_funct7_r` → NPU `regs`. hw_sim 108/108 (STALL 0 and 1, cycles equal to round 43 in every case); RERUN_OK (4 runs, 545 ms). LUT +1,444 (GEMM row capture, synthesis moved; `wa_cp` itself 10 LUTs), FF +625, BRAM 106 and DSP 240 unchanged. Merged into main 2026-12-13 (user's request). |
| 45 | 2026-12-13 | exp/ffn-xbank | FFN 1 → FFN 2 on chip: X bank region B (one RAMB36 per row, words 3072–4095; reset-and-OR read); GEMM `X_REGB` (flags[3]) reads X from region B, `Y_XBANK` (flags[4], with X_REGB, packed) also writes each output segment into region A; EWISE chain `X_BANK_B` (flags[12]). Driver: two X records (A, B); LayerNorm's X bank output goes to B, an FC on B puts its Y into A, FFN 2 uses X_KEEP. | 49,544,555 (521 ms) | 95 MHz | +0.275 ns fresh clone (WHS +0.007 ns) | 5/5 PASS, −4.4% (main 545 ms). FFN 2 401,013 → 336,951 cycles (7 per inference). BRAM 106 → 131 (97%), LUT 53,746. hw_sim 125/125 (STALL 0 and 1); host sim X_KEEP 125 → 160; `compare_models.sh 100` IDENTICAL; on / off (`NPU_DISABLE_FFN_XBANK`) identical on 100 random inputs; RERUN_OK. Merged into main 2026-12-13 (user's request). |
| 46 | 2026-12-13 | exp/ln-rest | Software only: LayerNorm dedup loop remembers the previous row's key, r and row table entries; a row with the same (m, r) reuses them, a row with the same r skips the r lookup (tables unchanged). | 49,529,395 (521 ms) | 95 MHz | round 45 bitstream (+0.275 ns) | 5/5 PASS, no change in ms (−15,160 cycles, within code-placement noise). Dedup per R = 125 call 16.1 K → 14.7 K. A probe shows the loop is instruction-bound (10.8 K with its data warm). Not merged on its own; reached main with round 47, which is built on it (2026-12-14). |
| 47 | 2026-12-14 | exp/ln-hwdedup | LayerNorm row dedup in the NPU: EWISE `LN_DEDUP` (flags[13], with `LN_FUSE`, M ≤ 256). The LUT adds U (255 thresholds on the SQD row sum) and Vr (the r of each step), built in Prepare from the r table and checked against it; per row an 8-step search gives r, a direct table numbers r and a 512-slot linear-probing table numbers (m, r), in order of first appearance; after the last row the NPU writes the row tables, ur / um and k1 / k2 (the D block). The LayerNorm tail runs its three launches from these tables (`TailFromTables`). Built on round 46. | 48,222,162 (507 ms) | 95 MHz | +0.136 ns fresh clone, twice (WHS +0.008 ns) | 5/5 PASS, −2.7% (main 521 ms); RERUN_OK (4 runs, 507 ms). LayerNorm R = 125 per call 118.2 K → 104.5 K (CPU 21.1 K → 9.9 K). hw_sim 138/138 STALL 0 (the 125 old cases with the same cycles as round 45) and STALL 1 (138/138); host sim 5/5, `compare_models.sh 100` IDENTICAL with and without `NPU_DISABLE_LN_HWDEDUP`. LUT 53,746 → 56,601 (89%; EWISE +2,704), BRAM 131, DSP 240. Worst path now in the smartconnect (route 9.1 ns), not in the NPU. Merged into main 2026-12-14 (user's request). |
| 48 | 2026-12-14 | exp/rowop-overlap | ROWOP: front FSM (WAIT, SUM, DRAIN, HAND) sums row r + 1 while back FSM (RECIP, OUT or the ROWSUM write) finishes row r; row buffer 4 slots and a second copy (SUM and OUT read separately); `sh` applied with `scale` at the end of RECIP; RECIP waits only for o1–o3 to be empty. | 47,880,246 (504 ms) | 95 MHz | +0.315 ns fresh clone, twice (WHS +0.012 ns) | 5/5 PASS, −0.7% (main 507 ms); RERUN_OK (4 runs, 504 ms). ATTN_PRE 296,410 → 228,176 cycles per inference; softmax 1000×125 in hw_sim 144,578 → 110,613. hw_sim 149/149 with STALL 0 and 1 (the 125 non-rowop cases with the same cycles as round 47). LUT 56,412, BRAM 131.5, DSP 240. Worst path now ROWOP `ll_i` → G LUTRAM write address (route 9.4 ns). Merged into main 2026-12-14 (user's request). |
| 49 | 2026-12-14 | exp/hbmm-pouter | GEMM `P_OUTER` (flags[5], plain mode without bias or X_KEEP, N ≤ 128; set by `npu_gemm_launch`, i.e. HEAD_BMM): W first and kept whole, then X; tiles pass-outer, so X passes 1–4 load under the compute; requantized segments into a pass buffer (the two bias banks, 1024 × 64 bit), an emitter reads rows back in order and a packer re-cuts them into aligned 8-byte segments that the writer merges into whole lines. | 47,437,994 (499 ms) | 95 MHz | +0.119 ns fresh clone, twice (WHS +0.009 ns) | 5/5 PASS, −1.0% (main 504 ms); RERUN_OK (4 runs, 499 ms). HEAD_BMM 445,092 → 357,624 cycles per inference. hw_sim 167/167 with STALL 0 and 1 (the 149 older cases with the same cycles as round 48); host sim 5/5. LUT 57,252 (+840), BRAM 131.5, DSP 240. Worst path CPU `npu_funct7_r` → NPU `regs` (route 9.85 ns). Merged into main 2026-12-14 (user's request). |
| 50 | 2026-12-14 | exp/105mhz | 100 MHz with CPU / NPU timing fixes: EX_clear no longer carries `redirect_flush`; the wrong-path instruction that enters EX on a redirect cycle is made a bubble by `kill_i` (= `ex_redirect_q`) on `pc_valid_o`. ALU operands are one 4:1 mux (WB / regfile / MEM / pc or imm) with a select formed in ID. EWISE dedup reads `p_val[sd_h]` one cycle early (`p_used_r`). GEMM P_OUTER `pb_free` registered. The builds tried on the way are in the notes below. | 47,549,644 (475 ms) | 100 MHz | +0.159 ns fresh clone (WHS +0.005 ns) | 5/5 PASS, −4.8% (main 499 ms); RERUN_OK, STRESS_MATCH, hw_sim 167/167 (STALL 0, 1). Not merged (user: results stay on the branch). |
| 51 | 2026-12-14 | exp/105mhz (software only, round 50 bitstream) | Compiler flags for our sources through `APP_DEFINES`: `-funroll-loops`, `-O2`, `-Os`, `-O1`, `-O2 -falign-functions=32 -falign-loops=32`. | 47,868,330 / 47,503,192 / 47,799,878 / 47,605,161 / 47,539,764 | 100 MHz | (same bitstream) | Dropped: +0.67% / −0.10% / +0.53% / +0.12% / −0.02%; all within the ±1% code-placement noise, none changes the ms (475–478). |
| 52 | 2026-12-15 | exp/105mhz (software only, round 50 bitstream) | Deferred NPU WAIT (CPU / NPU overlap): `npu_defer_next()` makes a launch return after START; `npu_sync()` waits before the next register write. Deferred: the last launch of FC, LayerNorm (chain), HEAD_BMM (last head), UNIFORM_ATTN (last chunk), ATTN_PRE. The interpreter calls `npu_node_begin()` before each node: FC and the AAML_* kernels do not sync there (no CPU access to memory before their first launch; their CPU paths sync), other nodes sync. | 46,802,156 (468 ms) | 100 MHz | +0.159 ns (round 50 bitstream) | 5/5 PASS, −1.57% (round 50 475 ms). Host sim 5/5, compare_models 100 IDENTICAL. Steps: FC + LN only 47,174,417 (471 ms); + HEAD_BMM / UNIFORM_ATTN / ATTN_PRE deferred 47,064,660 (470 ms); + LN / ATTN_PRE without node-begin sync 46,802,156. |
| 52b | 2026-12-15 | exp/105mhz | round 52 + LayerNorm's `rg` and `chain_t` launches also deferred (between them the CPU only prepares the next launch). | 46,748,439 (467 ms) | 100 MHz | +0.159 ns (round 50 bitstream) | 5/5 PASS, −0.11% (round 52); RERUN_OK (4 × 467 ms); host sim 5/5, compare_models 100 IDENTICAL. Kept. |
| 53 | 2026-12-15..17 | exp/105mhz | NPU line invalidations (coh) also while the CPU runs, not only during WAIT: `NPU.v` drops the `wait_pend` gate; `Backend_top.v` keeps `dcache_coh_req = coh_req_i & ~mem_busy` and adds `x_coh_dly` (that request one and two cycles ago: the only cycles `dcache_pro.v` can be in COH / COH_WR); `MEM.v` holds a dispatched access (`req_p` stays 1) while it is set. Software: the pending op's output range is recorded, ATTN_PRE syncs before reading the mask if it shares a line (`npu_sync_if_touches`); `npu_sync()` at the end of `InvokeSubgraph`. | 46,311,673 (463 ms) | 100 MHz | +0.048 ns, WHS +0.005 ns (fresh clone) | 5/5 PASS, −0.94% (round 52b 467 ms); RERUN_OK (4 × 463 ms), STRESS_MATCH, hw_sim 167/167 STALL 0 and 1, compare_models 100 IDENTICAL. Slack is small (main +0.119). Other ways to write the same function (fresh clone WNS): `coh_busy` decoded from `cs` −0.340 (5/5, 463 ms, measurement only); its own register computed from `ns` −1.214 (that register's path −0.293); the same plus MEM `req_held`: stopped; two 1-bit delay registers in Backend_top.v −0.512; a 2-bit shift register −0.060; the registers in MEM.v +0.047; renamed registers: synthesis failed (three builds at once); **renamed 2-bit `x_coh_dly` in Backend_top.v +0.048, kept**. |
| 54 | 2026-12-17 | exp/105mhz (not committed) | FULLY_CONNECTED with M = 1: the CPU computes 64/1024 of the output channels (cut at a 32-byte line of y) while the NPU runs the rest (deferred launch; xo = x + x_off made before the launch, then the CPU reads only W, bias and xo). | board profile, 2 samples: 11.73 M cycles per sample (round 53 9.17 M) | 100 MHz | round 53 bitstream | Dropped. Bit-exact (host sim split vs no split: 100 random IDENTICAL, golden PASS), but the CPU part costs about 14 cycles per MAC (estimate 3.5): its D-cache misses wait behind the NPU's 256-beat W bursts. NPU op time −57 K per sample, total +2.56 M. Balance would need about 1.8% of the channels on the CPU, below the 32-channel (line) step. |
| 55 | 2026-12-17 | exp/105mhz ad6184d | Toward 105 MHz (round 53 code at 105 MHz from a fresh clone: WNS −0.638 ns, 138 endpoints). ROWOP: RECIP of the next row overlaps OUT of this one (a mid FSM computes RECIP and shares lane 0's multiplier with OUT cycle by cycle; mx / scale / shift travel with each OUT entry). EWISE `mq_addr` as two adders then a mux; LN dedup reads `r_val` one cycle early (DD_RH); divider data registers without reset and one more output stage; D-cache write-back (WM) uses `lru_q`. | board profile, 2 samples: 9.109 M per sample (round 53 9.167 M); ATTN_PRE 110.9 K → 81.7 K per call | 100 / 105 MHz | 100: −0.051 ns (EX `rd_data2` → `ex_redirect_pc_q`); 105: −0.138 ns, 12 endpoints (fresh clone) | Not kept alone (negative slack at both clocks); measurement only, 2/2 PASS. The mux after the two `mq_addr` adders was folded back into the adder by synthesis (fixed in round 56). |
| 56 | 2026-12-17 | exp/105mhz d9598ac | round 55 + CPU: EX redirect PC stored as target / pc+4 / taken, selected in the next cycle; the RAS return redirect is sent once on the return's first ID cycle (not through the stall cone); D-cache FSM one-hot; reset `max_fanout` 300 → 100. NPU: Q·Kᵀ (P_OUTER, W not transposed) reads X pass 0 before W, so W group g can start as soon as it arrives; GEMM packer outputs selected by the merge step; GEMM read bus registered at the input; EWISE segment queue stores base and element separately (added on issue). | (not measured on the board) | 100 / 105 MHz | 105: −0.001 ns, 1 endpoint (divider stage 10 → 11, quotient select driving the R pins of `neg_q`); 100: −0.041 ns, 1 endpoint (D-cache `idx_alt` → `idx_cpu_w0`: tag LUTRAM read → compare → `ns_idle_f`) (fresh clones) | Not kept alone. At 100 MHz most near paths were worse than at 105 MHz: Vivado works less on an easier target. |
| 57 | 2026-12-17..18 | exp/105mhz c45f1de | round 56 + divider: each radix-4 step in two cycles (QSel picks the digit and registers it with the stage; QApply does the sub mux and the 3:2 compressor; 24 → 40 cycles per divide, Exec waits for DIV_done; host xsim of 40,036 random and edge DIV / DIVU / REM / REMU against the RISC-V definition: 0 errors, old and new). NPU command registered once inside the NPU before it writes `regs` or starts an engine (`NPU_done` of writes and launches still comes on the same cycle from funct3; status takes one more cycle). LDQ pointers / count 8 bits and registered empty / full flags (were 32-bit compares on the EX forwarding path). `PLATFORM_CLOCK_HZ` 105 MHz. | 46,052,782 (438 ms) | 105 MHz | +0.022 ns, WHS +0.010 ns (fresh clone) | 5/5 PASS, −5.4% (round 53 463 ms, main 499 ms); RERUN_OK (4 × 438 ms), STRESS_MATCH, hw_sim 167/167 STALL 0 and 1. Divide instructions are only in per-call code (`npu_ewise` 2, Softmax / Mean Eval), so +16 cycles per divide is negligible. Slack is small: the remaining near path is the D-cache load-hit check (`idx_fast_w0` → `idx_cpu_w1`, +0.022). |
| 57b | 2026-12-18 | exp/105mhz (reset, patch kept outside the repo) | round 57 + the D-cache tag RAM index copied four times (each half of each way's tag LUTRAM gets its own `dont_touch` select registers and mux; the one mux drove ~180 RAM address pins). | — | 105 MHz | −0.051 ns, 2 endpoints (fresh clone) | Dropped: the four extra select registers load `ns_idle_f`; worst path became EX_MEM `mem_addr` → `tidx_cpu` / FSM. |
| 58 | 2026-12-18 | exp/105mhz (measurement only, round 57 bitstream) | Tracer follow-up on the remaining NPU excess (round 57 profile, sample 2: TOTAL 9.114 M, npu_op 8.969 M, so the NPU is idle for only 145 K). ATTN_PRE (ROWOP, M = 1000, N = 125): launch not deferred (`-DEXP_ATTN_NODEFER`, not committed). | ATTN_PRE 83.5 K per call (deferred 83.8 K) | 105 MHz | (round 57 bitstream) | No change, so the CPU running next to it is not the cause. hw_sim: 71.7 K (STALL 0) / 73.3 K (STALL 1), i.e. 71.7 cycles a row against OUT's 63 (RECIP shares lane 0's multiplier with OUT); the board's +12 cycles a row is not in the stall model (likely DDR page / turnaround cost of the 125-byte unaligned row reads mixed with the writes; LN's 512-byte rows match the sim). Not pursued: a second multiplier needs a DSP (240 / 240 used) and multi-row reads need a new row splitter. |
| 59 | 2026-12-18 | exp/105mhz (measurement only, round 57 bitstream) | Where the NPU waits for the CPU: LayerNorm between the synchronous fused launch (flags 8448) and the rg launch (`-DEXP_LN_GAP` timers, patch not committed). | per LN call: 1.4 K from the fused launch's return to the rg launch, 1.8 K in the rg launch before START (`npu_ewise` itself: prepare 612, registers + GO 95, post 69; the rest in `Launch` / struct copy / `npu_is_model_const`) | 105 MHz | (round 57 bitstream) | About 55 K a sample (0.6%) of NPU idle time, most of the 145 K. Much more than the instructions need (cold I- / D-cache after the FC). Candidates: prepare the rg launch while the fused launch runs, only `rows` and START after it (~25 K, 0.3%). Other directions checked: UNIFORM_ATTN (12.3 K a call against 8 K: W transposed must be loaded whole before any tile; swapping operands needs a transposed X load, so a new GEMM mode or a transposed V), HEAD_BMM Q·Kᵀ (requant bound 8.0 K of 10.2 K in sim; DSPs full), LN LUT preload during the preceding FC (only the fused launch's 1600-word LUT can be hidden: ~27 K, 0.3%; the reader's `rq_ready` is shared by all engines and needs an arbiter for concurrent GEMM / EWISE requests). |
| 60 | 2026-12-18 | exp/105mhz (software only, round 57 bitstream) | LayerNorm (NPU dedup, chained tail): the fused launch (flags 8448) is deferred and the rg launch after it is built meanwhile (the same NpuEwise `Launch()` builds; after `npu_sync()` only its row count k1 is filled in). Until the sync the CPU touches only the stack and OpData. | 45,941,587 (437 ms) | 105 MHz | +0.022 ns (round 57 bitstream) | 5/5 PASS, −0.24% (round 57 46,049,946, 438 ms), about −22 K a sample as estimated in round 59; compare_models 100 IDENTICAL (host sim 5/5). Kept. |
| 61 | 2026-12-18 | exp/105mhz (RTL + software, not kept) | EWISE LUT preload: new NPU op OP_EWPRE (funct3 1, funct7 4) loads the LayerNorm fused-launch LUT (1600 words) while the preceding FC runs; the fused launch carries KEEP_LUT and waits only if the preload is unfinished. GEMM / ROWOP rq_ready gated by ~e_rq_valid. Host model and 5 hw_sim cases added. | 45,941,413 (437 ms) | 105 MHz | −0.065 ns (fresh clone; D-cache idx_fast_w0 → idx_cpu_w0, and a GEMM SRL route −0.014) | 5/5 PASS on the board (measurement only, negative-slack bitstream), compare_models 100 IDENTICAL. Net −174 cycles vs round 60: the LN fused launch dropped 24 K (590,684 → 566,661) but the preload takes read bandwidth from read-bound FCs (M=1 512×512 +8 K, M=125 flags 1 +3.2 K, 2048×512 +1.6 K). No gain and negative slack: dropped, branch reset to round 60. Patch kept outside the repo. hw_sim not finished (stopped when dropped). |
| 62 | 2026-12-18 | exp/105mhz (final check, round 60 code) | Final check before handing over: rules (`CLAUDE.md`, `docs/TA_QA.md`) against the branch; fresh clone of c26c790 built with `tools/hw_build_only.sh`, board run from that clone (`run_eval.sh`). README, HANDOFF and NPU_DESIGN updated for the branch. | 45,940,678 (437 ms) | 105 MHz | +0.022 ns, WHS +0.010 ns (fresh clone; same as round 57, bitstream differs only in the header timestamp) | 5/5 PASS; compare_models 100 IDENTICAL; 56.7 K LUT, 131.5 BRAM, 240 DSP. No forbidden file changed (`build_SoC.tcl`, `.xdc`, `tflite-micro/`, AXI, memory map, `mcycle`); `tflm_runner.cc` changes only behind `#ifdef`; clock a multiple of 5 MHz. |
| 63 | 2026-12-19 | exp/regw-stub (on exp/105mhz) | Lab menu test `a` (course `platform_test.cc`, "NPU Scalar Compute") failed on main and this branch: it sends funct3 0, funct7 5, rs1 100, rs2 200 and expects the course stub's `rs1 + rs2 + funct7` = 305; our REGW returned 0. `NPU.v`: REGW now answers in the registered-command cycle (like STATUS, +1 cycle per REGW) with `c_rs1 + c_rs2 + c_f7`, so the adder is fed by NPU registers, not the CPU-to-NPU route; START still answers at once. The driver ignores the value. C model returns the same; hw_sim checks every REGW's return value. | 45,946,169 (437 ms) | 105 MHz | +0.075 ns, WHS +0.005 ns (fresh clone; worst path D-cache `idx_fast_w0` → FSM) | 5/5 PASS (+5.5 K cycles for 5 samples, 0.01%: one cycle per REGW, about 1.1 K a sample); lab menu `a`: ALL PASS (32 checks); RERUN_OK (4 × 437 ms); compare_models 100 IDENTICAL; hw_sim 167/167 STALL 0 and 1 (every REGW return checked). Kept. Merged into main (fast-forward) on 2026-12-19 at the user's request, at 105 MHz; the 95 MHz round 49 version is main commit 1b1f2c4. |
| 64 | 2026-12-22 | exp/ln-ram-fix 53c76d8 | Do less work instead of the same work faster. Sparse FFN 2 (`npu_sparse.v`; neurons reordered, model pass 11), streaming LayerNorm engine `npu_ln.v` in place of EWISE, `AAML_SELF_ATTN` with uniform heads skipped dynamically and the V column sum from the GEMM drain (`Y_SUM`, `ACC_BIAS`; passes 12-13), reference rows (`REF`, pass 14), 128-byte write bursts, radix-2 divider (−4 K LUT). | 29,977,635 (285 ms) | 105 MHz | +0.063 ns, WHS +0.008 ns (fresh clone) | 5/5 PASS, −34.8% (round 63). STRESS_MATCH; Verilator 241/241 with 4 bus settings. First board run (ref1) gave wrong outputs, see Notes "RAM inference". |
| 64b | 2026-12-22 | exp/110mhz, exp/110mhz2 | Round 64 at 110 MHz, first as is (c110), then with the D-cache next-state logic as one-hot equations, split tag compare, late load sign bit and a shorter AXI read address path (m110). | — | 110 MHz | c110: −0.476 ns, 15 endpoints (D-cache FSM, load path, `u_rd`). m110: not finished, killed for lack of memory in routing (estimate −0.83 ns then) | Not kept at 110 MHz. The timing edits stay (D-cache lock step 100 M cycles identical, Verilator same cycles). |
| 65 | 2026-12-22 | exp/dram-banks (software + model, round 64 bitstream) | Place the arena and alternate LN outputs in other DRAM banks than the weights (MIG map BANK_ROW_COLUMN, 32 MB per bank), to avoid row reopening. | 29,971,514 (285 ms) | 105 MHz | (round 64 bitstream) | 5/5 PASS, no gain (−0.02%). Dropped: the bank conflict was not the cause. |
| 66 | 2026-12-22 | exp/r65 08a6742 | `NO_Y`: a GEMM output whose only reader is the next node, inside the NPU, is not written to memory (23 launches per sample). Write bursts up to 512 bytes, write FIFO 8 -> 32 lines. Includes the timing edits of 64b. Reason: round 64 profile (sample 1, TOTAL 5.70 M: FC 3.54 M, LN 0.95 M) against the RTL simulation: FFN 1 with REF took 367 K on the board vs 266 K, one LN 29.3 K vs 19.9 K, both with writes between reads. | 28,621,398 (272 ms) | 105 MHz | +0.136 ns, WHS +0.005 ns (fresh clone) | 5/5 PASS, −4.5% (round 64), −37.7% (round 63). Same sample after: TOTAL 5.25 M, FC 3.37 M, LN 0.78 M. compare_models 100 IDENTICAL; RERUN_OK (4 x 272 ms); STRESS_MATCH (15 values); lab menu `a` ALL PASS (32 checks); Verilator 271/271 with 4 bus settings. xsim: 271/271 with STALL 0 and with STALL 1, 0 mismatches (finished 2026-12-23, in chunks with `run_parallel.sh`, after the merge into local main). Three kinds of false failure came from the chunks, none from the RTL, and all pass when the chunk is right: a case with X_KEEP started without the case that filled the X bank (now checked), and cases 121 and 93 (packed, odd N) read a W channel nobody needs from W bank words no case had written, X in xsim, which the shared DSP spreads to the last real channel. Case 11 in front fixes 121; 93 has K = 1006 and needs case 12 (K = 2048), which the script now picks itself. |
| 67 | 2026-12-23 | exp/110c 482cf75 (not kept) | Round 66 at 110 MHz: one more register for the writes of the LN parameter tables, `dfifo` in four parts with their own write pointers, softmax S table in two block RAMs instead of four LUTRAM copies. Expected about 260 ms at equal cycles. | — | 110 MHz | **−0.111 ns**, TNS −0.334, 4 endpoints; WHS +0.009 ns (fresh clone) | Failed timing, not run on the board; `main` stays at 105 MHz. All NPU paths meet 110 MHz now; the 4 endpoints are in the CPU: fetch `pc_reg` → `pc_reg` (−0.111), D-cache data RAM → WB `r_result` (−0.101), MMU `mmu_dcache_addr_o` → D-cache `cs` (−0.093) and `idx_cpu_w0` (−0.028). LUT 50.4 K (79%), BRAM 134/135, DSP 240/240. Verilator 271/271. |

## Notes

- RAM inference (Vivado 2024.1, round 64). The LN engine's `rx` table was one
  true dual-port RAM for two lanes, with write and read address muxed onto one
  port. Synthesis dropped the mux: every write went to the read address, so all
  outputs were wrong on the board while RTL simulation passed. Found by running
  the synthesized netlist of `npu_ln` next to the RTL in lock step. Use simple
  dual-port RAMs (one write port, one read port). When the board differs from
  the simulation, compare node by node with `-DNODE_HASH` on board and host_sim.
- Where the time goes after round 66 (RTL simulation, sample 0, 5.30 M cycles).
  FFN 1 without REF is limited by the DSPs (5 launches, 332 K each, weights
  read in 264 K); FFN 2, FFN 1 with REF and the M = 1 FCs by the 4 B/cycle AXI
  read (about 1.9 M together). Pure NPU writes reach 3.8 B/cycle on the board,
  so LN is slowed by mixing reads and writes, not by the write path.
- Tried or analysed in rounds 64-66 and not used:
  - AXI reads in flight 2 instead of 16: sample 0 6.00 M -> 7.30 M.
  - REF for the other FFN 1 layers: nearly every column differs within each
    group of 25 rows (510-512 of 512), nothing to skip.
  - Weight compression: about 7.3 bits of entropy per weight.
  - More MACs from LUTs: about 8-11 K LUT for 25% more, not routable.
  - Reading through the CPU's AXI master: needs a data port between CPU and
    NPU, which the rules allow only for coherence.
- 110 MHz (`exp/110c` 482cf75) was built in round 67: −0.111 ns, only CPU
  paths left.
- Open, a software-only idea, not measured: the CPU loads weights and sends
  them to the NPU with custom instructions (ask the TAs first).

- NPU launch tracer (2026-12-17, exp/105mhz; `-DOP_PROFILE -DNPU_TRACE`,
  `tools/board/npu_trace.py <log>`). Every NPU launch is recorded by node,
  engine, flags and size with the NPU's own op cycles (WAIT's value), then
  compared with a simple lower bound (compute: GEMM array / EWISE quad rate;
  memory: bytes read / 4). Board, round 53 bitstream, sample 2 (153 launches,
  NPU op 9,024,052 of TOTAL 9,167,268):

  | node / engine | cycles | share | above bound |
  |---|---|---|---|
  | FULLY_CONNECTED GEMM | 6,907,780 | 76.5% | 181,892 (FC 125x2048x512: 97%, 125x512x2048: 99%) |
  | AAML_LAYER_NORM EWISE | 1,376,796 | 15.3% | 241,948 (the two 125x512 chain launches 82% / 85%) |
  | AAML_HEAD_BMM GEMM | 343,815 | 3.8% | 167,395 (Q·Kᵀ 125x64x125: 11.9 K per head vs 5.1 K compute, 4.0 K read) |
  | AAML_ATTN_PRE ROWOP | 221,890 | 2.5% | (1000x125 softmax, 111 K per call; the bound is rough) |
  | AAML_UNIFORM_ATTN GEMM | 147,431 | 1.6% | 51,243 (M = 1, 65%) |

  The big FCs run at 97–99% of the DSP bound, so their time can only drop
  with more MACs per cycle or a higher clock. The largest gaps over the
  simple bound are per-launch fixed costs in the small attention ops (load,
  then compute, then drain, without overlap between heads) and the LN chain's
  shared issue port (Findings 2026-12-14).

- Round 53 (coherence while the CPU runs, exp/105mhz).
  - **Why.** With round 52's overlap the NPU's writes waited for the CPU's WAIT
    (coh only during WAIT). OP_PROFILE counters (`npu_op`, WAIT's return
    values): sample 1 NPU op time 9,226,608 with deferral vs 9,016,708
    without, i.e. +2.3% of NPU stall. After round 53: 9,021,674 (the stall is gone),
    TOTAL 9,119,825, so the NPU is busy ~99% of the sample; further gains must
    come from the NPU ops themselves.
  - **Correctness.** COH is entered only from IDLE without a CPU request
    and with `~mem_busy`; the danger is an access dispatched in that cycle or
    the next one reaching the cache during COH / COH_WR, where its one-cycle
    request pulse would be ignored. MEM.v now holds `req_p` (fields are held
    by EX_MEM_Reg since mem_busy is already 1) until `x_coh_dly` is 0; while
    the access is in flight mem_busy blocks new invalidations, so the wait is
    at most two cycles. `dcache_idx_fast_nx` uses `req_p & reg_mem_fast` so the
    registered index select is right in the cycle the held access goes out.
  - **New software rule.** While an op is pending the CPU must not load or
    store any line the op writes (incl. the other bytes of its partial edge
    lines): a load after the invalidation but before the NPU's write would
    cache stale data. Only ATTN_PRE reads memory (the mask) before its first
    launch; it calls `npu_sync_if_touches`. `docs/NPU_DESIGN.md` §4.
  - **Timing.** The change is a few LUTs, but placement moves WNS by ±0.5 ns
    between functionally equal sources (see the list in the table).

- Rounds 52 / 52b (deferred NPU WAIT, exp/105mhz).
  - **Idea.** NOTES (round 3x, "Async NPU (not possible as is)") rejected
    an async NPU because `coh_req_o` is raised only while the CPU waits, so
    the NPU writer stalls until the WAIT. That stall is harmless for
    correctness and still leaves an overlap: after START the NPU loads its
    inputs and computes up to its first write while the CPU runs the rest
    of the node, the interpreter and the next node's setup. No RTL change.
  - **Why it is safe.**
    - The NPU writes nothing before the CPU's next WAIT, so any CPU cache
      maintenance done meanwhile (cleaning edge lines of the next output,
      inputs) reaches DDR before the NPU's writes, and the NPU's line
      invalidates come after any CPU read of those lines.
    - Each launch calls `npu_sync()` before writing NPU registers.
    - Only a kernel's last launch(es) are deferred, where the CPU reads and
      writes no tensor or scratch memory afterwards. Launches whose results
      the CPU reads (LayerNorm's fused launch: k1 / k2 from the D block)
      still wait at once.
    - Before each node the interpreter (patched `micro_graph.cc`) calls
      `npu_node_begin()`. It syncs unless the node is FULLY_CONNECTED or an
      AAML_* kernel: those touch no memory with the CPU before their first
      launch (the hazard would be a CPU store into a scratch buffer that
      aliases a dead tensor the pending op still reads); their CPU paths
      (fallbacks, UNIFORM_ATTN without a fixed softmax, ATTN_PRE table
      rebuild, LayerNorm without fusing) call `npu_sync()` first. Every
      other node (GATHER, STRIDED_SLICE, TANH, DEQUANTIZE, stock kernels)
      syncs, and the last node is a CPU node, so Invoke ends synced.
    - With `NPU_SW_COHERENCE` (invalidate after the op) nothing is deferred.
      `-DNPU_NO_DEFER` turns deferring off.
  - **Accounting.** `g_npu_busy_cycles` of a deferred op now runs from its
    START to the end of its WAIT (it includes the overlapped CPU time), so
    OP_PROFILE numbers are not comparable with older rounds; build with
    `-DNPU_NO_DEFER` for those.
  - **Board** (round 50 bitstream): 46,748,439 cycles, 467 ms, 5/5;
    RERUN_OK. `tools/board/rerun_runs.py` now forces the DTR reset for run
    0 too: under WSL three attempts in a row got no SYNC on run 0 (the SYNC
    printed after programming is gone when the port opens).

- Round 50 (100 MHz, exp/105mhz, on main 1b1f2c4; by the second
  development line, kept on its branch).
  - **Profile first** (main 1b1f2c4 at 95 MHz, fresh-clone bitstream, WNS
    +0.119 ns, board 5/5, 47,491,248 cycles, 499 ms; `final_prof_main.log`,
    sample 1, 9.42 M): FC 74.6%, LayerNorm 16.5%, HEAD_BMM 3.8%, ATTN_PRE
    2.4%, UNIFORM_ATTN 1.8%; NPU busy 96% of the sample, D-cache maintenance
    1%, CPU about 3%. FC is at the DSP limit, so the clock is the largest
    lever left (−5%); software can win at most about 3%.
  - **Builds tried** (each a fresh clone of the branch, unmodified
    `build_SoC.tcl`; WNS / WHS):
    - Step 1: main, only `PLATFORM_CLOCK_HZ` 100 MHz: +0.105 / +0.005 ns.
      Board 5/5, 47,551,056 cycles, 475 ms; RERUN_OK; STRESS_MATCH.
      315 setup paths under 0.4 ns (CPU EX forwarding → ALU → EX/MEM
      0.105; branch compare → redirect → EX_clear → EX control registers
      0.113–0.220; EWISE `sd_h` → dedup LUTRAM write enables 0.128; GEMM
      `e_t` → `pb_free` → `do_pop` 0.134; CPU → NPU register nets 0.145).
    - Step 1 again with Vivado limited to 4 threads (`general.maxThreads` in a
      separate `Vivado_init.tcl`): +0.105 / +0.005 ns, the same. A build of
      the same sources is deterministic; the ±0.3 ns spread in these notes
      comes from source changes moving the placement.
    - Step 2 = step 1 + EX_clear without `redirect_flush` (Exec.v `kill_i`): +0.009 ns;
      the EX_clear paths left the list, EWISE `sd_h` became the worst. Board
      5/5, 47,550,976 cycles (no change), STRESS_MATCH.
    - Step 3 = step 2 + ALU operand mux + EWISE `p_used_r` + GEMM `pb_free_r`: +0.159
      / +0.005 ns, 88 paths under 0.4 ns. Worst: LSU load queue count →
      EX `reg_alu_sel` (12 levels). Board 5/5, 47,549,644 cycles, 475 ms;
      RERUN_OK (4 × 475 ms; the first attempt got no SYNC, WSL); STRESS_MATCH;
      hw_sim 167/167 STALL 0 and 1 (105 min each, run in parallel).
    - Step 4 = step 3 + `lsu_queue.v` pointers / count narrowed to 1 / 2 bits (the
      2-entry queue used 32-bit registers) + `max_fanout = 16` on GEMM
      `df_wp` / `df_rp`: +0.085 ns, 674 paths under 0.4 ns, worst now 0–1
      logic levels (reset nets, CPU → NPU registers). Only the queue:
      +0.050 ns. Only max_fanout: +0.053 ns. Reverted: past step 3 the
      structural fixes are smaller than the placement spread.
  - **Kill logic (why it is safe).** On a redirect cycle EX_en = 1, so ID's
    wrong-path instruction enters EX. On the next cycle `ex_redirect_q` is
    1: `pc_valid_o` is 0, so EX_start (unit starts, `mem_req`, MUL/DIV, NPU),
    `EX_has_result` (MEM_clear, forwarding enables), `control_resolved` /
    `fencei_flush` and `EX_live_reg_wr_en` are all 0; EX_done is 1, so it
    leaves at once, and EX_clear (`ex_redirect_q`) keeps ID out of EX. RAS
    already moved on that admission before (it moves on EX_en, not on
    EX_clear) and is undone by `ex_redirect_q` as before.
  - **ALU operands.** ALU_done = ALU_start, so the ALU result is used only
    in an instruction's first EX cycle, where `started` is 0 and the
    forwarded operand equals `current_fwd_data`. The select (0 WB, 1
    regfile, 2 MEM, 3 pc / imm) is formed in ID from the forwarding select
    and ALU_sel1 / ALU_sel2 and registered (`reg_alu_sel`).
  - **GEMM `pb_free_r`.** From last cycle's `e_t` (grows by at most 1 a
    cycle: at worst one cycle late to become true) and forced false for the
    cycle after `d_tb` grows (`tb_chg`); set true at start (e_t = d_tb = 0).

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
- Round 5 (70 MHz). Method: open the routed checkpoint at 65 MHz and list
  every path with slack < 1.099 ns (the 70 MHz margin), grouped by
  source → destination. Failing groups and fixes:
  - EX_MEM → instruction queue (1066 endpoints, 0.133 ns): the queue's
    `accept = ~full | pop` put the whole stall chain on the queue write
    enable. `Inst_buf` stops at count ≥ 14 and only one fetch is in flight,
    so the queue never fills: `accept = ~full`.
  - EX_MEM → D-cache (0.483 ns, 15 levels): `dispatch_is_fast` was decoded
    from the held EX_MEM fields every cycle in front of the tag-RAM address
    mux. Now decoded from EX_MEM_Reg's input and registered with the same
    en/clear (`r_MEM_fast`), which is the same value at all times.
  - EX → I-cache / fetch PC enables (0.485 / 0.795 ns, 18–19 levels): after
    the branch compare the path went `redirect_flush` → RAS clear → RAS
    predict → `redirect_valid_o`. Rewritten as
    `redirect_flush | (ras_hint & ~ras_block)` (same function).
  - NPU: GEMM `d4` → 256-bit row capture (fanout), ROWOP `NW` compare
    (precomputed `NW-1`), EWISE LUT write (registered; reads start ≥ 3 cycles
    after `lut_ready`), X-bank write port (fanout).
  - Checks: NPU testbench 24/24 with STALL 1 and 0; the CPU RTL compiles in
    iverilog (no CPU-level simulation exists, the board run is the test).
  - Result: WNS +0.234 ns at 70 MHz. Cycles also dropped slightly
    (182.70 M → 180.97 M) although the DDR clock is unchanged.
- Round 6 (model rewrite):
  - **Graph.** Every RESHAPE except the first one was either
    FC → RESHAPE → TRANSPOSE (Q/K/V) or TRANSPOSE → RESHAPE → FC (context).
    All TRANSPOSEs use perm `[0,2,1,3]` and feed or consume a BATCH_MATMUL.
  - **Tool.** C++ against TFLM's `schema_generated.h` object API (no Python
    TFLite schema was installed). TFLM's flatbuffers copy has no implicit
    default allocator, so the builder needs an explicit `DefaultAllocator`
    (otherwise it segfaults).
  - **Cache.** The 8 per-head GEMMs each write a strided column block. Run
    one at a time through `npu_gemm`, each would clean the whole 64 KB span
    (strided output). `head_bmm.cc` instead prepares the output once as a
    contiguous region and launches the heads with `npu_gemm_launch`. That is
    safe because together they overwrite every byte.
  - **Profile (sample 1, 31.5 M).** FC 17.3 M, ADD 3.7 M, MUL 3.4 M, MEAN
    2.2 M, HEAD_BMM 1.6 M, SOFTMAX 1.2 M, SQD 1.0 M, SUB 0.8 M. Cache
    maintenance dropped from 1.5 M to 0.8 M.
  - **Checks.** Host simulation 5/5. The board model is byte-identical to the
    one `run.sh` produces.
- Round 7 (per-node trace, sample 0, before the change):
  - LayerNorm, 17 instances of about 391 K each (about 21% of the total):
    MEAN 49 K (NPU 20.8 K + CPU tail), SQD 59 K, MEAN 37 K, ADD eps 12 K,
    RSQRT 5 K, then MUL 40 K, MUL 61 K, MUL 40 K, SUB 45 K, ADD 43 K.
  - SQD and MUL x·g each spent about 19 K re-cleaning `x`. The CPU nodes in
    between (MEAN tail, RSQRT) had bumped the clean epoch, although their only
    stores are their own small outputs.
  - The fix: `npu_note_cpu_write(p, len)` drops just the clean records that
    overlap `[p, p+len)` and stops that node from bumping the epoch.
  - Attention per layer: MUL (×0.125) 119 K, ADD mask 132 K, ADD const
    (3.9e-9, ≈0) 116 K, SOFTMAX 149 K.
- Round 8 / 8u (attention):
  - **The finding.** The score scaling `MUL(S, 0.125)` has output scale
    ≈ 39.3 and zero point 127: the quantizer shared that range with the
    −10000 mask. For 6 of the 8 layers (all but 2 and 5), TFLM's MUL returns
    127 for every one of the 256 int8 scores. The mask chain's own
    `MUL(·, −10000)` is also constant (127 = real 0) for every input. So in
    those layers every softmax row is identical (uniform over the 125
    tokens), whatever the scores. Q, K and Q·Kᵀ cannot affect the output.
  - **8u, `uniform_attn.cc`.** The op computes one softmax row (TFLM ADD and
    softmax arithmetic on the mask), then one context row `p·V` as `m = 1`
    GEMMs. The output projection then runs on one row and the residual ADD
    broadcasts it. Prepare re-checks the constant MUL with TFLM's
    `MulElementwise`. It is exact for any input and mask (the mask goes
    through the real chain). This is the TAs' "softmax whose output is
    constant" case, but it also deletes 12 FC layers' worth of work, so it
    is kept on a branch until the user decides.
  - **Board results.** 8u alone: 1710 ms. 8u with [CLS] row: 1598 ms. 8u
    with [CLS] row and ATTN_PRE: 1564 ms. Round 8 (ATTN_PRE + [CLS] row,
    without 8u): 1965 ms.
  - **[CLS] row.** The region is grown backwards from the final
    STRIDED_SLICE over row-wise ops. Its outside inputs of shape `[1, T, *]`
    or `[T, *]` are sliced to row 0 by inserted STRIDED_SLICEs. The
    expected saving was about 2 M cycles; the measured saving was 1.6 M
    (with 8u).
  - **Check.** `host_sim -r 200` (random ids, leading-1 masks of random
    length, random 0/1 masks every 4th trial). The outputs are byte-identical
    to the stock model for round 8 and for 8u (191 distinct outputs).
- The host simulation needs a clean build (`rm -rf tools/host_sim/build`) after
  removing a patch file. Otherwise stale objects make it fail misleadingly.
- Round 9 (MEAN tail table):
  - **Finding.** In the round-7 trace each MEAN took 37–76 K cycles, but only
    about 21 K of that was NPU time. In the host simulation, this model's
    MEAN scales (`input_scale / output_scale`) are 100–2300. The Q32
    fixed-point tail's safety margin grows with the scale, so 0–64 of 125 rows
    per call fell back to the soft-float expression (about 1,000 cycles per
    row).
  - **Change.** The expression is monotone in the row sum: integer→float,
    ÷inner, ×scale (> 0), +bias, round, +zp, clamp. So the output is a step
    function. Prepare finds the first sum of each of the 255 steps by
    evaluating the stock expression (an estimate, then galloping, then
    bisection). The table is 1 KB per node in the arena. Invoke does an
    8-step binary search per row. The Q32 code is gone. Without a table
    (scale ≤ 0), the stock expression runs row by row.
  - **Result.** 137.59 M → 132.27 M cycles (1965 → 1889 ms), about 1.06 M per
    sample. Prepare is not timed.
  - The model's 34 MEANs all have inner = 512. Rows are 125, or 1 in the
    [CLS]-row layer.
- Round 10 (MEAN direct table) and measurements from the same session:
  - **MEAN.** A temporary counter showed the round-9 binary search costing
    about 94 cycles per row (0.375 M per sample), because of data-dependent
    branches. The 255 steps of this model's MEANs span at most about 1,300
    consecutive sums, so Prepare now also builds a byte table indexed by the
    clamped sum (≤ 2048 bytes; binary search otherwise).
  - **EWISE CPU overhead** (profiled sample 1). ADD/SUB/MUL/SQD cost about
    5.4 K non-NPU cycles per call (138 calls). About 2 K of that is inside
    `npu_binary_int8` (shape folding, LUT lookup). The rest is the TFLM kernel
    wrapper, the interpreter, and about 1.2 K per op of profiler overhead
    (profiled 26.59 M vs unprofiled 26.26 M for sample 1). Planning in
    Prepare would save at most about 0.2 M per sample. Not done yet.
  - **Async NPU (not possible as is).** The idea was to return after START
    and WAIT only before the next command or a CPU data access, overlapping
    the 3–6 K per-op CPU overhead with NPU work. But NPU.v raises
    `coh_req_o` only while the CPU is stalled in WAIT (the D-cache COH state
    assumes no CPU traffic). So the NPU writer would stall until the WAIT.
    This needs a change to the coherence arbitration in the CPU, so it
    waits for the user's decision.
  - **75 MHz analysis** (70 MHz routed checkpoint, paths with slack < 0.95 ns):
    - ROWOP `ld_i` → `rmax` / `lmax` (0.234 ns, 13 levels: the row-max
      compare chain).
    - D-cache tag lookup: `cs` / `mem_fast_active` → index mux (3 LUTs,
      fanout 360) → distributed tag RAM → compare → hit → stall → EX
      register / instruction queue CE / LRU WE / WB load data (0.28–0.85 ns,
      ~1,000 endpoints).
    - EX forwarding → branch compare → redirect → instruction queue CE
      (0.345 ns).
    - The SRT divider (0.995 ns, borderline).
    - About 1 ns has to be cut in several places, some of them by changing
      CPU pipeline timing. Not started.
  - **Where the remaining time goes** (sample 1, about 26 M):
    - FC 16.1 M is at about 97% of the 200 MAC/cycle peak.
    - LayerNorm is about 15 passes over 64 KB each, about 4 M (17 LNs).
    - HEAD_BMM Q·Kᵀ (K = 64) is limited by the 2 requant lanes (100
      cycles/tile vs 64 for compute).
    - Only 14 of 240 DSPs are free, so the hardware options (fused LN
      engine, wider EWISE, more requant lanes) are resource trade-offs for
      the user to decide.
- Round 13 (75 MHz):
  - **ROWOP.** Stage 1 registers the word max and its flags (first/last
    word, slot). Stage 2 keeps the running max and writes `rmax[slot]` on the
    last word. `rmax` now lands one cycle after `ld_row` moves, the same edge
    as `ld_row_d` and the buffer write, so C_WAIT reads it at the same time
    as before.
  - **D-cache index.** `idx_cpu_w0/w1 <= (ns == IDLE)` and `idx_alt` holds the
    index of the next non-IDLE state: `idx_i` (→ WM/RM, as `hold_idx_i`),
    the next `walk_idx` (CL_*), or `coh_idx` (COH; the NPU keeps `coh_line`
    stable while `coh_req` is high). Index = `idx_cpu ? idx_i : idx_alt`:
    one LUT level instead of three. The duplicated select register
    (`dont_touch`) splits the 360-load index net per way.
  - **Instruction queue.** `ram_q` is written on `accept && push_i` alone; the
    flush (branch redirect) only resets the pointers and count.
  - **Cycles vs ms.** Cycles rose 2.3% (DDR latency is fixed in ns, so it
    costs more cycles at a higher clock), the period fell 6.7%.
- Round 14 (80 MHz). The first build failed by −0.807 ns. Fixes:
  - **Reset trees.** `CPU.v` and `NPU.v` each make a local reset (asserted
    asynchronously, released after 2 cycles, `max_fanout = 300`). The board
    reset no longer drives thousands of flops directly.
  - **SRT divider.** The quotient/remainder select is registered
    (`div_out_r`, `div_done_r`): one more cycle per divide (21 → 22), same
    result.
  - **RAS.** The stack entry is written on a call regardless of `fire`; the
    stack pointer still obeys `fire`, so a dropped call leaves an unused
    entry above `sp`.
  - **D-cache data.** `data_block32B` selects its RAM write data by `mem_wr`
    only (refill vs CPU store). `data_o_sel <= match1` picks the way of
    `cpu_data_o` from a register. This is correct because the data is only
    used on the `dcache_data_vld_o` cycle, one cycle after the lookup.
  - **Branch unit.** It reads `current_fwd_data1/2` (the forwarded operands
    of this cycle). A branch resolves only in its first EX cycle
    (`started == 0`), where these are the same values as before.
  - Tool: `tools/hw_build_only.sh` builds the bitstream like `make prog`
    without programming the board.
- Round 15 (fused LayerNorm):
  - Each LayerNorm was 10 ops, each paying about 5 K cycles of CPU overhead
    (plan, NPU start, cache notes), plus a MEAN/RSQRT pass of its own. The
    custom op keeps the stock order of steps and each step's stock
    arithmetic (NPU binary ops when they fit, else the stock reference
    functions), so it is bit-exact by construction. ADD(v, eps) → RSQRT is a
    256-entry table built in Prepare; an input `v` whose ADD would be
    out of range is flagged in `v_ok` and reported as an error.
  - Checked with `host_sim compare_models`: identical outputs to the
    unfused model on 200 random inputs, and 5/5 golden on the board.
  - `docs/NPU_DESIGN.md` now also carries the round-14 (80 MHz) numbers;
    the round-14 edit of that file had silently failed.
- Round 16 (write coalescing + registered forwarding select):
  - Before: every 8-byte EWISE output segment was one 2-beat AXI burst, so
    EWISE was bound by write transactions (~320 cycles per row instead of
    256). The merge buffer joins contiguous segments of one 32-byte line
    and flushes on a full line, a non-contiguous segment, or 15 idle cycles.
  - 75 MHz: +0.011 ns, 1360 ms vs 1397 ms (round 13), 5/5 PASS.
  - 80 MHz: −0.267 ns. Every failing path is in the CPU: EX forwarding
    select (rd == rs compare, fanout 61) → branch compare →
    `control_direction_miss` → redirect (fanout 206) → I-cache
    `cpu_inst_o` / instruction buffer / ID pc, plus EX_MEM → ALU and
    EX_MEM → DSP. The NPU change only moves the placement. A second build
    with a precomputed forwarding enable (`rd != 0` folded into the
    pipeline register) and `cpu_inst_o` loaded only in IDLE got −0.494 ns:
    placement noise (about ±0.3 ns) is bigger than these fixes. Worst path
    then: WB `rd` (fanout 68) → two LUTs of rd == rs compare / priority →
    forwarding mux → branch compare (carry chain) → redirect → `pc_en`.
  - Fix: register the select. ForwardUnit now runs on ID's rs1/rs2 and on
    `rd_next_o` / `fwd_en_next_o` of EX_MEM_Reg and Writeback (= en ? D :
    Q, cleared by clear, the PipelineRegister rule), and the 4-bit select is
    a PipelineRegister next to rs1/rs2 in Exec. Only the first EX cycle reads
    `current_fwd_data*` (later cycles use `held_fwd_data*`, branches resolve
    in the first cycle), and in that cycle the registered select equals the
    old combinational one. Result +0.337 ns, the best margin at 80 MHz so
    far, so 85 MHz may be worth a try.
  - Board: 98,854,893 cycles, 1235 ms (round 15 software).
  - Profile before this round (sample 1, 20.41 M): FC 13.46 M (66%),
    AAML_LAYER_NORM 4.91 M (24%), ADD 0.69 M, attention ops 0.95 M, the
    rest 0.4 M; NPU busy 19.55 M.
- Round 17 (LayerNorm row sharing):
  - An EWISE pass costs about 33 K cycles for 125×512 whether an input is
    broadcast or not (testbench), so a LayerNorm was ~6 such passes. Now
    `r·γ` runs on k1 rows, `m·rg` and `β − ms` on k2 rows (k1 ≈ 4–22,
    k2 ≈ 11–81 for the public samples): sample 1 went from 19.71 M to
    18.85 M, i.e. LayerNorm 4.9 M → about 4.0 M.
  - The data dependence is only in speed: with all rows distinct it does the
    same work as before plus the table read (one burst of 4·R bytes).
  - The table shares read tag 7 with ROWOP; each engine only takes data
    while it is busy.
  - 85 MHz probe on the round-16 hardware: −0.212 ns (to be analyzed).
- Round 18 (LayerNorm CPU part). mcycle counters per section (temporary
  build, average of 34 calls, cycles): row sum 1 20.1 K, MEAN tail 3.6 K, SQD
  33.4 K, row sum 2 19.6 K, MEAN tail 3.6 K, RSQRT loop 2.8 K, dedup 12.6 K,
  rg 6.1 K, ms 13.4 K, t 14.6 K, xs 36 K, y 36.2 K. Dedup was ~100 cycles
  per row, mostly D-cache misses on freshly cleared stack tables. With
  persistent stamped tables: −188 K cycles over 5 samples (~5.5 K per
  LayerNorm). Running the dedup on the CPU while the NPU computes `xs` would
  hide the rest, but that is the async-NPU change the user has to decide on.
- Round 19 (85 MHz). Three builds:
  - a (round-16 hardware, 85 MHz): −0.212 ns. Worst paths: D-cache index
    (MEM's address mux → the cache's index mux, fanout 176) → tag RAM →
    compare → hit → `mem_confirmed_hit` → `admit_stall` → `req_inst` →
    instruction-queue CE.
  - b (index from registers: `idx_fast_i` / `idx_slow_i` chosen by a
    per-way register of MEM's next-cycle select): −0.188 ns, 18 paths, all
    still tag compare → `mem_confirmed_hit` (1.27 ns of route) →
    admission → instruction-queue CE.
  - c (also drop the confirmed-hit admission shortcut, so a second memory
    instruction waits for the first one): +0.205 ns. Board: 5/5 PASS,
    95,635,959 cycles (+0.6% vs round 17's 95.09 M), 1125 ms.
  - d (c with the dead logic removed: `mem_confirmed_hit_o`, RAS's own
    clear; the RAS now uses `EX_clear`, which is the same signal): +0.045 ns
    (placement noise; same logic). Board with round-18 software: 5/5 PASS,
    95,405,955 cycles, 1122 ms. Merged (`out_v11_85.bit`).
  - Clean-clone check: a fresh clone of origin/main, `make prog`, software
    build and menu `t` gave WNS +0.045 ns, 5/5 PASS, 1122 ms (same as above).
- Round 20 (90 MHz, exp/clock90):
  - a (round-19 RTL at 90 MHz): −0.164 ns, 32 paths in two groups:
    D-cache `idx_cpu_w0` → tag RAM → compare → hit → store write enable →
    `SDPBRAMD` `bypass_we` synchronous-set pin (fanout 32, 1.65 ns route),
    and EX forwarding select → ALU → branch/JALR target → fetch `pc_reg`
    (−0.098 ns).
  - b (`bypass_we` split into a registered address match and a registered
    write enable, ANDed after the flops): −0.164 ns, unchanged. Synthesis
    put part of the write-enable logic back onto the new flop's set pin.
  - c: `extract_reset = "no"` on that flop, and the control-transfer target
    from its own adder in Exec.v (`(sel1 ? rs1 : pc) + imm`, the same sum the
    ALU's ADD gives) instead of the ALU output. +0.119 ns. Board: 5/5 PASS,
    95,562,040 cycles (+0.16% vs 85 MHz), 1061 ms. Merged (`out_v12_90.bit`).
- Round 21 (95 MHz, exp/clock95). Placement noise is about ±0.3 ns, and at
  95 MHz many CPU paths sit within it, so every fix was kept even when the
  next build was worse overall.
  - a (round-20 RTL): −0.425 ns, 73 endpoints. Groups: branch compare →
    `redirect_flush` → `req_inst` → instruction-queue `rd_ptr` CE (−0.425);
    D-cache tag compare → store byte enables (−0.148); EX forwarding → DSP
    multiplier cascade (−0.124); small ones to the BTB and fetch PC.
  - b: multiplier in two stages (operands registered on start, product one
    cycle later, `MUL_done` one cycle later: +1 cycle per multiply);
    `req_inst_o` without `~redirect_flush` (the queues flush on that edge
    anyway and flush wins over pop). −0.233 ns; left: MEM address → LRU RAM
    → refill way → data RAM byte enables, and data RAM → load align → WB.
  - c: WMEND / RMEND / RECOMP use `lru_q` (the LRU bit one cycle late; the
    index is fixed and the bit unchanged there). −0.428 ns, 128 endpoints:
    a worse placement, the branch → fetch PC path back at −0.400 ns and the
    store byte-enable path at −0.428 ns.
  - d: stores are written to the data RAM one cycle after the hit, from
    registered copies of enable / index / word / mask / data (see
    `data_block32B.v` for why nothing can read the line in between except
    through the SDPBRAMD bypass). +0.023 ns.
  - Extra check beyond golden (multiplier and store timing changed): a
    temporary menu test (not committed) ran 200k random
    MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM (edge operands 0, −1, INT_MIN,
    INT_MAX) and 400k mixed byte/half/word stores with immediate loads,
    whole-line writes and same-set conflicts over 256 KB (8× the D-cache).
    Every checksum matched the host build of the same code.
  - Found on the way, in the dev tool only: `run_board.py`'s warm runs were
    unsafe. Opening the UART resets the SoC (DTR; a new serial session
    prints the boot ROM's SYNC with no key sent), so the `l`,`r` keys it
    sent went to the ROM and `warm_reboot` never ran. The D-cache valid and
    dirty bits are distributed RAM without a reset (`way_32Bx512.v`, course
    code), so the previous run's lines survived: stale rodata (a printf
    format half old, half new) and old `.data` written back over the upload
    (AllocateTensors failed, or a hang, even with an identical binary). A
    write-back probe read over JTAG-AXI showed stores followed at once by
    `fence.i`, and evicted lines, all reach DDR correctly, so the CPU is not
    at fault. Fix: at the end of a run, while the port is still open,
    `run_board.py` leaves the app through lab menu `r` (write back + evict),
    and the next run is warm only if that worked. The grading flow is
    unaffected: after `make prog` only the boot ROM has run, then `make run`
    resets and uploads the whole image; emulated exactly at 95 MHz
    (configure, DTR reset, full upload, `t`): see below.
- Round 22 (100 MHz, exp/clock100). Nine builds; the failing paths moved
  around between builds (placement noise about ±0.3 ns), so fixes were kept
  as long as the structure they removed was real.
  - a (round-21 RTL): −0.753 ns, 89 endpoints. EX → EX/MEM through the
    ALU's negated shift amount; MEM → WB load word select; D-cache → WB;
    EX → pending buffer (two adder chains for SUB); EX forwarding → divider
    abs/normalize; ROWOP `NWm1` compare in front of the byte max.
  - b (shift amount from `InB`, ADD/SUB one chain with `invB` as carry-in;
    divider input stage, +1 cycle per divide; ROWOP all-bytes and tail max
    in parallel; D-cache load word from a registered offset): −0.529 ns.
    Left: D-cache → WB, and branch compare → redirect → frontend.
  - c (load word as one 16:1 mux over both ways' lines; `max_fanout = 32`
    on `redirect_valid`): −0.895 ns, 353 endpoints. Every top group was the
    same structure: forwarding mux → branch compare → `br_taken` →
    `redirect_flush` (fanout 144) → EX_clear (292 loads) or the frontend
    (PC, queue pointers, I-cache FSM, 1.3–1.8 ns nets). Replication did not
    help: the I-cache sits far from EX.
  - d: the EX redirect (valid, PC, `fence.i` invalidate) goes to the
    frontend from registers, one cycle later; ID is also cleared on that
    cycle. EX bubbles clear only valid/control bits (~270 data flops no
    longer on EX_clear). −0.269 ns, 27 endpoints. Board: 5/5 PASS,
    about 96.1 M cycles (+0.35%), 961 ms.
  - e: D-cache `COH` split into compare (registered) and clear; RAS no
    longer looks at `redirect_flush` (moves on `EX_en & ~admit_block`, and
    `undo` restores the pointer on the next cycle); ID's memory-op flag
    predecoded from the opcode before the ID register. −0.031 ns, 4
    endpoints (store hit → dirty-bit write enable through the other way's
    compare). Board: 5/5 PASS, 96,240,819 cycles.
  - f: store writes not gated by `hit` (each way's enable needs only its own
    match). −0.353 ns: now `redirect_flush` → ID_en (CE of ~100 ID flops).
  - g: ID no longer sees `redirect_flush`: on the redirect cycle EX_clear
    keeps ID's instruction out of EX; on the next cycle `ex_redirect_q`
    empties ID (enable and clear) and bubbles EX again. The RAS stack write
    is blocked on the undo cycle too. −0.090 ns (I-cache index → valid
    array → hit → FSM). Board: 5/5 PASS, 96,239,716 cycles.
  - h: I-cache tag and valid read through a register (like its data BRAM;
    `hit` already required the index to be the previous cycle's), valid
    written with tag/data in UPDATE so RECOMP reads the new line. −0.316 ns:
    branch compare → BTB counters. Board: 5/5 PASS.
  - i: BTB training (`resolve_*`) registered. **+0.079 ns.** Board: 5/5
    PASS, 96,245,415 cycles (+0.48% vs round 21), 962 ms.
  - Extra check (branch, RAS and cache behavior changed): the temporary
    stress menu test from round 21, extended with control flow (recursion
    up to depth 19 against the 8-entry RAS with data-dependent second
    calls, indirect calls through a table, 400k data-dependent branches and
    a switch), matched the host build on every checksum.
  - Grading flow from a fresh clone of the commit (`make prog`, full
    upload, `t`): +0.128 ns (the same sources build slightly differently
    from a clean tree), 5/5 PASS, 96,248,927 cycles, 962 ms.
- Round 23 (4-lane EWISE, exp/ewise4). Approved by the user as a resource
  trade-off (it uses 10 of the 14 free DSPs; the device is now at 240/240).
  - Profile before (100 MHz, sample 0, 19.5 M): FC 13.5 M, LayerNorm 3.55 M
    (NPU 2.76 M), ADD 0.71 M, HEAD_BMM 0.45 M, ATTN_PRE 0.42 M, SOFTMAX
    0.30 M, UNIFORM_ATTN 0.21 M, GATHER 97 K. After row sharing (round 17)
    the gain is smaller than the 6% estimated in the 12-09 findings: only
    passes with a broadcast input (LayerNorm `x − m`, the attention pre-chain
    table lookup, GATHER copies) were limited by compute; passes reading two
    full rows stay at 2 elements/cycle (4 B/cycle read port).
  - RTL: `cs_e` steps by 4, each lane takes byte j of the word (byte 0 when
    broadcast), and the collector puts two words into one 8-byte segment
    (`seg_nbytes = 4·pos + cnt`). hw_sim (all EWISE cases incl. odd sizes,
    broadcast, B row table) passes with and without memory stalls.
  - a: −0.283 ns, CPU only (WB → EX forwarding select via `EX_clear`;
    D-cache → WB load data). NPU +1.95 K LUT, mostly the 8 distributed-RAM
    LUT copies.
  - b: forwarding select not cleared on a bubble: −0.286 ns, now EX → RAS →
    I-cache FSM and the load path (placement moved).
  - c: LUTs in block RAM (4 RAMB36, NPU back to +0.3 K LUT vs main):
    −0.472 ns, all on D-cache → WB (the load data crosses from the D-cache
    BRAMs at Y≈40 to WB at Y≈100).
  - d: fast-path load extraction rewritten (exhaustively equal to the old
    one for every load/store mask and ctrl, iverilog): −0.175 ns, same path.
  - e: WB result selected by `mem_fast_active` / `mem_busy` (registers)
    instead of `mem_writeback_valid`; valid because WB writes only on the
    completion cycle while an access is in flight. **+0.022 ns.**
  - Board: 5/5 PASS, 95,051,498 cycles, 950 ms (−1.2%). The CPU stress test
    (temporary menu item, reverted) matched the host on every checksum.
  - Grading flow from a fresh clone of the commit (`make prog`, full
    upload, `t`): +0.102 ns, 5/5 PASS, 95,060,255 cycles, 950 ms.
- Round 24 (EWISE B block + 32-entry write FIFO, exp/ewblock). Not merged.
  - Idea: LayerNorm `x·rg` / `xs + t` read B rows through the row table, so
    B row reads interleave with A. Block mode loads all of B (≤ 64 KB) into
    the B buffer once, then streams only A. The write FIFO went from 16 to
    32 entries so more writes could be outstanding.
  - hw_sim passed (8 new block cases, both stall modes; the testbench's AW
    queue had to grow to 64 with back-pressure). Board: 5/5 PASS,
    95,180,313 cycles, 951 ms (main 950 ms).
  - Board bench (temporary menu item, 125×512 int8, cycles): write-only copy
    24.4 K (main 26.2 K), i.e. about 2.6 B/cycle written; ROWSUM read-only
    21.5 K (3 B/cycle). Table mode k=81: 33.4 K (35.9 K); block mode k=81:
    42.6 K, slower, because the block load is not overlapped with A. ADD
    35.6 K → 33.2 K with the deeper FIFO, but `x − m` 29.8 K → 32.4 K and
    ATTN_PRE +23%: the board's DDR path, not the NPU, sets these rates, and
    xsim (no DDR model) does not predict them.
  - Lesson: element-wise passes are at the board's memory rate (≈ 3 B/cycle
    read, ≈ 2.6 B/cycle write); only removing passes or bytes helps.
- Round 25 (packed GEMM, exp/ewsum). FC was 13.35 M of 19.16 M cycles per
  sample at about 95% of the 200 MAC/cycle peak, with no DSPs left.
  - Packing: DSP48E1 A port takes `w_a·2^16`, D takes `w_b`, the pre-adder
    sums them, B takes `x + x_off` (9 bits). `|w_b·x| ≤ 32640 < 2^15`, so the
    low field's wraps are visible on bit 15 (1→0 with a positive product,
    0→1 with a negative one); a 12-bit counter per DSP tracks them and the
    drain recovers `LO = c·2^16 + p[15:0]`, `HI = p[43:16] − c`. No guard
    bits and no weight range limit (any int8 weights, any `x_off`).
  - Board bench before (main) / after, cycles: 125×512×512 181,891 /
    101,082; 125×2048×512 724,482 / 400,985; 125×512×2048 675,027 /
    348,386; 1×512×2048 267,143 / 267,150 (W stream at 3.93 B/cycle);
    plain mode (`w_off = 1`) unchanged; output CRC of the packed run equals
    main's. Read rate by request size (ROWSUM): 64 B-beat rows 2.44 B/cycle,
    128 2.98, 512 3.49: ROWOP pays about 40 cycles per row request.
  - Build a failed placement (needed 69.9 K LUTs): the behavioral pre-adder
    was mapped to a second DSP ("C+A:B"), so 200 multipliers spilled into
    LUTs. Build b instantiates DSP48E1: NPU 22.0 K LUT (+8 K), +8 RAMB36,
    WNS +0.182 ns on the first try.
  - hw_sim (now linked with `unisims_ver`, about 5.5 min per stall mode):
    7 new packed cases including K = 2048 with every product +32640 (the
    largest sums) and with ±32640 products (many wraps both ways).
  - Board: 5/5 PASS, 66,652,592 cycles, 666 ms (−29.9%). CPU stress test
    matched the host.
  - **Dev build ≠ clean clone.** The same commit built from a fresh clone
    (the TA flow, `make prog`) gave WNS −0.428 ns, against +0.182 ns in the
    worktree. The worktree's block design / `.xci` files had been
    regenerated by earlier builds, which changes placement. Only the clean
    clone counts: reset `Platform/hw/srcs/sources_1/bd` before a dev build,
    and always confirm with the clean flow before merging.
  - Clean-clone failing paths (CPU, not NPU): D-cache tag LUTRAM read → tag
    compare → valid/dirty/LRU LUTRAM write enables (IDLE's flush,
    invalidate, store-hit dirty and hit LRU updates), −0.428 ns; EX
    forward → branch compare → `EX_clear` → EX control registers, −0.291 ns.
    Fixes: IDLE's metadata writes go one cycle late from registers (separate
    read / write address LUTRAM, bypass for a read of the same set in the
    next cycle); `reg_rd` is no longer cleared on a bubble (every consumer is
    gated by a cleared control bit). Clean clone with both: WNS +0.115 ns,
    5/5 PASS, 66,643,679 cycles, 666 ms; CPU stress test matched.
- Round 26 (multi-line NPU write bursts, on top of round 25). Not merged.
  The write-only EWISE bench (64 KB out) stayed at 26.1 K cycles with up to
  4-line AW bursts: the limit is upstream of the AXI writer (EWISE credit
  flow), not the per-line coherence handshake (about 5 cycles per line).
  Builds −0.304 / −0.135 ns. Patch: `logs/patches/round26_wrburst.patch`
  (outside the repo).
- Round 27 (EWISE row sums, exp/ewrowsum). Profile at 666 ms (sample 1,
  13.2 M): FULLY_CONNECTED 7.83 M (close to 400 MAC/cycle plus the
  weight-bound M = 1 layers), LayerNorm 3.35 M (17 × 197 K), ADD 0.66 M,
  HEAD_BMM 0.45 M, SOFTMAX 0.30 M. A LayerNorm was about six 64 KB passes and
  writes (≈ 2.5 B/cycle) bound them.
  - The SQD pass now writes nothing: the collector adds the valid bytes of
    each requantized word (stage A) into a row accumulator (stage B) and
    sends one 4-byte segment per row. A data segment has the writer port
    first; a finished sum waits in one register. With Y written too, rows
    need N ≥ 5 so a row always has a free cycle before the next sum.
  - Board: 64,329,859 cycles (−2.31 M, ≈ 136 K per LayerNorm), 643 ms.
  - **Testbench bug found:** `tb_npu.v` had `NCASES = 24` while
    `gen_tests` wrote 37 cases, so EWISE cases 9–13 and all ROWOP cases had
    not run since the GEMM case list grew. run.sh now passes the count from
    `ncases.txt`; all 44 cases pass in both stall modes.
  - Repeated `make run` without `make prog` failed here and on main
    (round 28 fixes it); round 27 itself merged together with rounds 28/29.
- Round 28 (D-cache cleared at reset, exp/dcinit). **Found while checking
  the grading flow:** after `make prog` and one `make run`, a second
  `make run` without `make prog` crashed right after "Samples: 5" (back in
  the boot ROM, "SYNC"), on main 7ed1a80 as well. The D-cache valid / dirty
  bits are LUT RAM without a reset (course code), so the UART DTR reset of
  `make run` keeps the previous program's lines, and the boot ROM's
  `fence.i` writes their dirty data back over the image just uploaded.
  - Fix: after reset `dcache_pro` walks all 512 sets once (state `INIT`,
    512 cycles) and clears valid and dirty of both ways, without write-back.
    Unit check (iverilog, scratch `tb_dcinit.v`): all bits preset to 1 →
    all 0 after the walk, and a following `fence.i` writes nothing.
  - Board test (now `tools/board/rerun_test.sh`): program once,
    then `make run`-style runs A, A, B (the 5 samples in reverse order: other
    test data at the same addresses, like a hidden test set), A. Main:
    run 2 crashes. With the fix: 4 × 5/5 PASS.
  - Opening the UART under WSL (usbipd) does not always give the DTR reset
    edge (no "SYNC"); the test forces one (DTR low, then high). That is the
    host side, not the design.
  - Clean clone at 100 MHz: WNS +0.031 ns.
- Round 29 (95 MHz, exp/safe95). The user's priority is the basic score
  (any failed basic item, e.g. negative slack, zeroes the project), so the
  submission runs at 95 MHz for margin: clean clone WNS +0.267 ns (100 MHz:
  +0.031 ns). Merged although slower than 666 ms (user's decision).
  - Board: 64,105,941 cycles, 674 ms, 5/5 PASS; slightly fewer cycles than
    at 100 MHz (DDR latency is fewer cycles at a lower clock). Repeated runs
    A, A, B, A: 4 × 5/5 PASS. CPU stress test matched the host.
- Tools (no design change): the repeated-run check and the CPU stress test,
  until now only in a local scratch folder, are in the repo for the handoff:
  `tools/board/rerun_test.sh` (+ `rerun_runs.py`, `reverse_samples.py`) and
  `tools/board/cpu_stress/run.sh`. Both checked on the board with
  `out_v20_95.bit`. `run_eval.sh` now defaults to `Platform/build/out.bit`.
- Tools (2026-12-12, no design change): per-step timing inside a kernel,
  `Platform/sw/project/step_profiler.h` (`STEP_*` macros; first compiled
  with `OP_PROFILE`, since round 30 only with their own flag
  `STEP_PROFILE`) and `tools/board/step_sum.awk`; `layer_norm.cc` has ten
  marks. The default build is the same program as main: identical
  instructions and addresses, identical `.rodata` / `.data` / model, except
  15 `TF_LITE_ENSURE` line numbers in Prepare's error messages. (A first
  version stored the `SharedRowsTail` status before returning it, which
  changed the register allocation of `Eval`; the plain `return` keeps it.)
  - **Profile of main 398bfe3 (95 MHz, sample 1, unmodified build):**
    TOTAL 12.69 M; FULLY_CONNECTED 38 calls 7.82 M (62%, NPU 7.67 M),
    AAML_LAYER_NORM 17 calls 2.83 M (22%, NPU 2.08 M, cache 0.15 M, CPU
    ≈ 0.60 M), ADD 0.67 M, HEAD_BMM 0.45 M, SOFTMAX 0.30 M, UNIFORM_ATTN
    0.21 M, ATTN_PRE 0.19 M. NPU busy 11.41 M (90%); CPU-only ≈ 1.06 M.
  - **LayerNorm per step** (sample 1, average of the 15 R = 125 calls,
    cycles total / of which CPU): x row sums 23.5 K / 1.5 K, MEAN tail → m
    5.2 K / 5.2 K, SQD row sums 25.2 K / 2.6 K, MEAN tail + RSQRT → r 7.1 K /
    7.1 K, dedup 15.0 K / 15.0 K (12.6–18.2 K, grows with k2), rg 6.5 K /
    3.5 K, ms 13.7 K / 2.3 K and t 14.9 K / 2.6 K (6.6 K at k2 = 11, 34 K
    at k2 = 111), xs 39.5 K / 1.7 K, y 39.3 K / 1.6 K (NPU 35.6 K each).
    The two R = 1 calls (last layer) take 36 K each. The marks add about
    5 K CPU cycles per call (17 calls: 2.92 M against 2.83 M unprofiled;
    NPU and cache match within 0.3%), so compare CPU parts relatively.
  - Reading: removing the x row-sum pass (residual ADD writing the row sums,
    which EWISE `ROW_SUMS` already supports) would save ≈ 0.36 M per sample
    (≈ 2.8%); dedup plus the two MEAN tails are ≈ 0.40 M of pure CPU
    (38–120 cycles per row for table lookups: likely D-cache misses, not
    yet measured); the NPU driver costs 1.5–3.5 K per launch.
- Round 30 (residual ADD folded into LayerNorm, exp/add-ln).
  - **Why this target.** The main profile above (404fae2, sample 1): FC
    7.82 M (62%) is bound by weight bandwidth and the DSPs are all used;
    LayerNorm 2.83 M plus its residual ADD 0.67 M is the next block. The
    LayerNorm step timing showed the first step (x row sums, 23.5 K per
    call, almost all NPU reading the whole tensor again) can go away: the
    ADD that produces x can write the row sums itself (EWISE `ROW_SUMS`,
    round 27). Estimate ≈ 0.36 M per sample (≈ 2.8%).
  - **Model (pass 6, `FoldResidualAdds` in `pass_layernorm.cc`).** In this
    model every LayerNorm input x is an ADD(a, b) that nothing else reads.
    The pass requires: the ADD is x's producer and x has one reader, no
    fused activation, 2 inputs / 1 output, all int8 with per-tensor
    quantization. Then the LayerNorm becomes version 2 with inputs
    (a, b, γ, β, eps), the ADD's output quantization is kept in the custom
    options, and the ADD is removed. All 17 match; 96 → 79 ops.
    `--no-addln` turns it off, and the output without it is byte-identical
    to the committed round-29 model.
  - **Kernel.** Version 2's Prepare computes the ADD parameters with the
    stock `AddOpParams` code and checks shapes and types; Eval calls
    `npu_binary_int8_row_sums()` (EWISE ADD with `NPU_EW_ROW_SUMS`, Y kept)
    into a scratch buffer, then continues with x = that buffer and the
    returned sums. If the NPU cannot take it (fewer than
    `NPU_EW_MIN_COLS_SUMS_AND_Y` = 5 columns, unsupported broadcast), it
    runs the stock `BroadcastAdd4DSlow`, declares the store
    (`npu_note_cpu_write`) and sums the rows on the CPU. The two R = 1
    calls of the last layer take the NPU path too (C = 512).
  - **Checks.** `compare_models.sh 100`: IDENTICAL (98 distinct outputs),
    golden 5/5. CPU fallback: host sim built with `-DNPU_DISABLE_EWISE`
    gives outputs identical to the stock model on 100 random inputs.
  - **Board (95 MHz, main's bitstream, no RTL change).** 5/5 PASS,
    62,429,024 cycles, 657 ms (main 64,167,458 / 675 ms re-measured the
    same day; 64,105,941 / 674 ms in round 29). Per sample −0.34 to
    −0.35 M (−2.7%). With `layer_norm.o` in the linker hot list:
    62,417,476, 657 ms; within run-to-run noise, kept because CLAUDE.md
    asks for per-node kernels in the hot list.
  - **Profile after (OP_PROFILE only, sample 1).** TOTAL 12.32 M (main
    12.69 M). AAML_LAYER_NORM 17 calls 3.13 M (NPU 2.32 M, cache 0.15 M);
    no ADD op any more (main: LayerNorm 2.83 M + ADD 0.67 M = 3.50 M). NPU
    busy 11.11 M (main 11.41 M). EWISE 242 calls, 0 fallbacks.
  - **LayerNorm steps after** (separate step run, sample 1, average of the
    15 R = 125 calls, cycles): add with row sums 44.5 K (CPU 5.8 K), MEAN
    tail → m 5.1 K, SQD row sums 24.7 K, r 7.1 K, dedup 15.1 K, rg 6.9 K,
    ms 12.8 K, t 15.2 K, xs 39.1 K, y 39.1 K. The ADD pass reads two int8
    tensors and writes one, so it costs about what main's ADD (≈ 39 K) and
    the x row sums (23.5 K) did together minus the second read of x.
  - **Tool fix.** With both `OP_PROFILE` and the step marks on, the
    `[STEP]` printing happened inside the op and LayerNorm's `[PROF]` grew
    to 29.3 M. The step marks now need `-DSTEP_PROFILE`, and the docs say
    to time steps in a separate run.
  - **Docs fix.** The [CLS] pass rewrites 24 ops and slices one input (the
    tool's own count); the docs said 25 and 2, which were the numbers
    before uniform attention. TA_QA: the "last layer query row 0" item
    needs nothing more, because the last layer is a uniform layer.
- Round 31 (software overhead, exp/sw-overhead, merged to main).
  - **Why this target.** Profile of main 2be6f85 (sample 1, OP_PROFILE):
    TOTAL 12.36 M; FC 7.80 M (NPU 7.67 M, compute- and weight-bound),
    LayerNorm 3.18 M (NPU 2.33 M, cache 0.16 M, CPU ≈ 0.69 M), HEAD_BMM
    0.45 M, SOFTMAX 0.30 M, UNIFORM_ATTN 0.21 M (softmax row on the CPU
    every call), ATTN_PRE 0.20 M, GATHER 94 K (61 K NPU, 125 launches),
    and the CPU-only mask chain QUANTIZE 49 K + SUB 16 K + MUL 12 K + CAST
    10 K + RESHAPE 5 K. NPU busy 11.12 M, so ≈ 1.0 M per sample is CPU
    work. The CPU parts were the cheap targets: ≈ 0.1 M for the mask chain,
    ≈ 0.05 M for GATHER, ≈ 0.04 M for the UA softmax row, ≈ 0.1–0.2 M for
    LayerNorm's driver setup.
  - **Pass 7 (`pass_const.cc`, `FoldConstantMuls`).** A MUL with a
    constant int8 scalar operand, per-tensor quantization and no fused
    activation is evaluated offline with TFLM's `QuantizeMultiplier` and
    `reference_integer_ops::MulElementwise` on all 256 values of the other
    input. If all results are equal, the output tensor gets a constant
    buffer with that value and the MUL is removed; then ops whose outputs
    nobody reads (and that are not graph outputs) are removed until none is
    left. Here it is the mask's `MUL(·, −10000)` (always 127; the same fact
    as the 2026-12-09 padding-skip finding), so CAST, SUB, QUANTIZE and
    RESHAPE go too: 79 → 74 ops. The mask graph input stays (unused, still
    written by the runner; TFLM gives unused inputs a valid buffer).
    `--no-const` gives the round-30 model byte for byte.
  - **UNIFORM_ATTN.** With a constant mask, Prepare computes
    x = ADD(c1-chain, mask) per column through the existing table and runs
    the stock `reference_ops::Softmax` once; Eval only runs the context GEMM.
  - **GATHER.** Up to `NPU_EW_MAX_TABLE_ROWS` rows in one EWISE launch: A is
    a zero byte broadcast, B rows come through the row table (table +
    id·row_len), LUT LA = 0 / LB = identity, identity requant. The LUT is
    built in Prepare (`ensure_copy_lut()`), not at the first Invoke.
  - **LayerNorm.** Prepare fills one `NpuEwise` per step
    (`npu_binary_setup()`; the ADD with row sums through `npu_binary_plan()`,
    single launch only); Eval copies it and sets pointers and sizes
    (`Launch()`), instead of re-deriving the op setup, LUT lookup and shape
    folding in every call. Dedup row addresses use a shift when C is a
    power of two.
  - **Checks.** `compare_models.sh 100`: IDENTICAL (98 distinct outputs),
    golden 5/5, no LUT built inside Invoke. Board with main's bitstream:
    sw1 (pass 7 + UA + GATHER) 5/5 PASS, 61,245,179 cycles, 644 ms; sw2
    (+ LayerNorm) 5/5 PASS, 60,348,210 cycles (12,182,648 / 11,919,489 /
    12,006,198 / 12,076,259 / 12,163,616), **635 ms** (main 657 ms).
  - **Profile after (sample 1).** TOTAL 11.95 M; LayerNorm 2.97 M (NPU
    2.31 M, cache 0.15 M, CPU ≈ 0.51 M), FC 7.80 M, HEAD_BMM 0.45 M,
    SOFTMAX 0.30 M, ATTN_PRE 0.19 M, UNIFORM_ATTN 0.17 M, GATHER 41 K
    (NPU 29 K), STRIDED_SLICE 20 K (2 calls), TANH 10 K, DEQUANTIZE 7 K.
    NPU busy 11.06 M; EWISE 238 calls, 0 fallbacks.
- Round 32 (small software items, exp/sw-overhead, merged to main).
  - **Profile before (round 31, sample 1).** See round 31; LayerNorm steps
    (separate STEP_PROFILE run, 15 R = 125 calls, cycles per call): add with
    row sums 40.6 K (CPU 2.2 K), MEAN tail → m 4.4 K, SQD row sums 23.8 K
    (CPU 1.3 K), MEAN tail + RSQRT → r 6.6 K, dedup 14.9 K, rg 4.1 K, ms
    12.7 K, t 13.2 K, xs 38.6 K, y 38.9 K (each launch now ≈ 1 K of CPU).
    Ops run once per sample still cost 6–10 K each (DEQUANTIZE of 2 values
    6.7 K, TANH 10 K, each STRIDED_SLICE 10 K), mostly cold code.
  - **Pass 8 (`pass_slice.cc`).** A STRIDED_SLICE with begin 0 and stride 1
    on every axis and as many output as input elements copies its input.
    When only FULLY_CONNECTED data inputs read it, they read its input and
    the slice is removed (TFLM's FC never uses the input shape). Here: the
    classifier's `[:, 0, :]` of the one-row last layer. `--no-slice` gives
    the round-31 model byte for byte.
  - **ATTN_PRE.** The table G_m was built in Eval on the first call (2 × 256
    chain evaluations in sample 0). With a constant, single-valued mask
    Prepare builds it and Eval skips the per-call uniformity check.
  - **LayerNorm r.** When the MEAN tail of sq has a direct table and every v
    in it passes the RSQRT check, Prepare composes the tables (row sum → r);
    the dedup loop then reads r from the SQD row sums itself, and the
    separate r pass is gone. Otherwise the old path (and its error check)
    runs.
  - **Board** (main's bitstream): 5/5 PASS, 60,087,169 cycles (11,977,202 /
    11,902,193 / 11,994,009 / 12,061,042 / 12,152,723), **632 ms**. Against
    round 31: sample 0 −205 K (the ATTN_PRE tables), samples 1–4 −11 to
    −17 K each, less than the ≈ 80 K estimated for the r merge plus the
    slice (code placement moves totals by about ±1%, so the steady-state
    part is within noise).
  - Checked and dropped: on-chip B rows for `x·rg` / `xs + t` is round 24
    (block load not overlapped; writes at ≈ 2.6 B/cycle bound the passes).
- Round 33 (ROWOP input remap, exp/rowop-remap, merged to main).
  - **Why this target.** Round 31 profile (sample 1): `AAML_ATTN_PRE` 2
    calls 193 K (NPU 185 K): one EWISE table pass that reads the 1000×125
    scores and writes C, which SOFTMAX (2 calls, 299 K) then reads again.
    With the input bytes mapped through the chain table while ROWOP loads a
    row, C is never written or read: estimate ≈ 0.19 M per sample.
  - **RTL (`npu_rowop.v`).** Flag 5: the LUT read is 2304 bytes instead of
    2048 (G = 64 words after E and S; G[v] is byte v & 3 of word v >> 2).
    G is kept in four 64×32 LUTRAM copies, one per byte lane. Row words go
    through one register stage (`rv_d`, mapped through G when the flag is
    set, else unchanged) before the row max and the row buffer; the LUT
    words do not, and G is complete before the first row word arrives. For
    both modes (SOFTMAX and ROWSUM), one extra cycle of latency per op.
  - **Software.** `AAML_ATTN_PRE` version 2: options gain C's quantization
    and the softmax beta; Prepare gets the softmax parameters from TFLM's
    `CalculateSoftmaxParams` (a stand-in int8 tensor with C's quantization)
    and builds the ROWOP table E, S (`fast_softmax_copy_tables()`) and G_m
    (constant mask). Eval: one `npu_rowop()` with `NPU_RO_SOFTMAX |
    NPU_RO_REMAP`; a non-uniform mask (or `NPU_DISABLE_ROWOP`) computes C
    into a scratch buffer on the CPU and runs `fast_softmax_int8()`. Pass 9
    (`pass_attnsm.cc`) makes the version-2 ops; `--no-attnsm` gives the
    round-32 model byte for byte. The C model (`npu_model.cc`) maps the
    bytes the same way.
  - **Checks.** hw_sim: 5 new ROWOP cases (softmax with a random and with a
    monotone chain-like G, odd sizes and alignment, one column, the largest
    row, a rowsum through G): 49/49 with STALL 1 and 0. `compare_models.sh
    100`: IDENTICAL (98 distinct outputs), golden 5/5. Host sim with
    `-DNPU_DISABLE_ROWOP` and the new model: identical to the stock model on
    the same 100 inputs.
  - **Build (fresh clone of 4c9b3a8, unmodified `build_SoC.tcl`).** WNS
    +0.153 ns, WHS +0.008 ns, 0 failing endpoints, 95 MHz (10.526 ns); LUT
    51,157 (80.7%), BRAM 108.5, DSP 240 (unchanged). Bitstream kept locally
    as `test-plan-before-code/bits/remap95.bit`. ROWOP 3,265 LUTs (1,254 as
    LUTRAM), about +0.26 K for the four G copies and the stage.
  - **Board.** 5/5 PASS, 59,079,876 cycles (11,772,126 / 11,704,218 /
    11,790,284 / 11,863,598 / 11,949,650), **621 ms**: −0.20 M per sample,
    as estimated. `rerun_test.sh`: runs 0–3 each 5/5 PASS, 621 ms,
    `RERUN_OK`.
- Round 34 (EWISE stride-0 input loaded once, exp/ewise-once, merged to main).
  - **Why.** Several EWISE passes broadcast one row to all rows through a
    row stride of 0: the residual ADD of the uniform-attention layers (the
    projected context is one row), `β − ms` (β for every pair row) and
    `r · γ`. The engine still read that row once per output row.
  - **RTL (`npu_ewise.v`).** `a_once` / `b_once` are latched at start
    (stride 0; for B only without the row table). Only row 0's request is
    issued for such an input, its rows-loaded check becomes "row 0 loaded",
    and the compute stage reads buffer slot 0 for every row.
  - **Checks.** hw_sim: 6 new cases: 55/55 with STALL 1 and 0.
  - **Build (fresh clone of dcd805c).** WNS +0.155 ns, WHS +0.007 ns; LUT
    51,209 (80.8%), BRAM 108.5, DSP 240 (`test-plan-before-code/bits/once95.bit`).
  - **Board.** 5/5 PASS, 58,719,485 cycles (11,705,151 / 11,643,319 /
    11,719,976 / 11,786,025 / 11,865,014), **618 ms**: −72 K per sample.
- Round 35 (EWISE fused LayerNorm mode, exp/ln-fuse, merged to main).
  - **Why this target.** Profile of round 33 (sample 1, 11.71 M):
    FULLY_CONNECTED 7.79 M (at its compute / weight-bandwidth limits),
    AAML_LAYER_NORM 2.94 M (NPU 2.32 M, CPU ≈ 0.48 M). Per LayerNorm with
    R = 125: ADD with row sums 40.6 K, CPU MEAN tail 4.5 K, SQD row sums
    23.9 K (a second read of x), dedup ≈ 15 K, rg + ms + t ≈ 25 K, xs 38.6 K,
    y 38.9 K. The SQD pass and the MEAN tail need only x and its row sum,
    which the ADD pass has on chip: estimate up to 0.4 M per sample.
  - **RTL (`npu_ewise.v`, `npu_requant.v`).** Flag 8. The LUT read is 5120
    bytes: LA, LB (ADD), LA2, LB2 (SQD; lane RAMs now 1024 words) and the 256
    MEAN thresholds T (LUTRAM; T[k] = `MeanTailTable.steps[k + 1]`, T[255] =
    INT32_MAX). Rows are issued ADD(0), ADD(1), SQD(0), ADD(2), SQD(1), ...:
    an ADD row writes x and also stores it in a 2-slot x buffer; its row sum
    goes to a binary search over T (two cycles per step) that gives m; the
    SQD row reads x from the buffer, uses m as the B index into LB2, and goes
    through `npu_requant2` (a requant with two parameter sets chosen per
    value; regs 18–22 hold the second set). The SQD row sum is written as
    `(m << 24) | (sum & 0xFFFFFF)`.
  - **Software.** `layer_norm.cc` Prepare builds the 1280-word table when the
    ADD and SQD run on the NPU, rows are shared and r comes from r_direct
    (all 17 LayerNorms here); Eval makes one launch and the dedup loop takes
    m and the SQD sum from the words. `-DNPU_DISABLE_LN_FUSE` keeps the old
    path. The C model (`npu_model.cc`) implements the mode.
  - **Checks.** hw_sim: 9 fused cases (LayerNorm shape, A stride 0, odd
    sizes and alignment, one row, the shortest rows, 300 rows of 8 so the
    searches run back to back, 2048 columns, every m = 127, every m = −128;
    different clamp bounds per set): 64/64 with STALL 1 and 0.
    `compare_models.sh 100`: IDENTICAL. Host sim with
    `-DNPU_DISABLE_LN_FUSE`: identical to the stock model on the same 100
    inputs. (The steps table is checked against TFLM's MEAN for every
    possible row sum in host-sim builds of `fast_mean_tail_build`.)
  - **Build (fresh clone of f0c6df5).** WNS +0.245 ns, WHS +0.017 ns; LUT
    51,932 (81.9%), BRAM 109.5, DSP 240 (`test-plan-before-code/bits/fuse95.bit`).
    A first build was killed in synthesis (out of memory while a host-sim
    `make -j16` ran): do not run both at once on this machine.
  - **Board.** 5/5 PASS, 57,355,621 cycles (11,435,397 / 11,369,308 /
    11,453,923 / 11,514,281 / 11,582,712), **603 ms**: −0.27 M per sample.
  - **Limit found (xsim trace, no stalls).** An ADD row now issues in a
    burst and is bound by the writer (512 bytes in about 234 cycles), while
    the writer idles during the following SQD row (128 cycles): the fused op
    takes 46.8 K cycles in xsim against 33.0 K for ADD with row sums.
    Interleaving ADD and SQD quads would spread the writes.
- Round 36 (fused LayerNorm, interleaved issue, exp/ln-fuse2, merged to main).
  - **Why.** Round 35's xsim trace: an ADD row issued as a burst and waited
    on the writer (about 234 cycles for 512 bytes) while the writer idled
    during the SQD row.
  - **RTL (`npu_ewise.v`).** ADD and SQD rows are two issue streams with
    their own element counters. An ADD row can start once the SQD row two
    before it has issued (its x buffer slot); an SQD row once its m is
    known. When both can issue they alternate. The collector assembles
    segments only from ADD quads, and ADD and SQD rows have separate row
    accumulators.
  - **Checks.** hw_sim 64/64 with STALL 0 and 1. xsim (no stalls), 125×512:
    46.8 K → 35.1 K cycles (ADD with row sums: 33.0 K).
  - **Build (fresh clone of 29ff306).** WNS +0.093 ns, WHS +0.010 ns; LUT
    51,799 (81.7%), BRAM 109.5 (`test-plan-before-code/bits/fuse2_95.bit`).
    The worst paths are the D-cache `idx_cpu_w1` → `dcache_data_vld_o` and
    the NPU read data fanout (`u_rd/out_data` → EWISE `lw_d`, GEMM
    `xb_wd`), which this round did not change: placement noise, but the
    margin is small.
  - **Board.** 5/5 PASS, 56,646,415 cycles (11,295,391 / 11,228,211 /
    11,312,343 / 11,371,316 / 11,439,154), **596 ms**: −0.14 M per sample.
- Round 37 (EWISE B row reuse, exp/brow-reuse, merged to main).
  - **Why.** `x · rg` and `xs + t` read their B row through the row table
    for every output row (128 KB read per pass). Host-sim count over the 5
    samples (75 LayerNorms with R = 125): consecutive rows change their rg
    row only 34.7 times on average (k1 = 9.8 distinct), their t row 103.6
    times (k2 = 50.8).
  - **RTL (`npu_ewise.v`).** The request generator compares each table
    entry with the previous one; an equal entry issues no B request. A
    4-entry FIFO (at most 2 rows ahead of the compute stage) holds, per
    row, the index of the load it uses; the compute stage waits for that
    load and reads its buffer slot (index bit 0). A slot is overwritten
    only by the load two after it, whose row is at least two rows past the
    last user.
  - **Checks.** hw_sim: 5 new cases (runs of 40, pairs with row sums, one B
    row for 256 rows, odd sizes with sums only, a cyclic table with no
    repeats): 69/69 with STALL 1 and 0.
  - **Build (fresh clone of the WIP commit).** WNS +0.064 ns, WHS +0.006
    ns; LUT 51,889 (81.8%), BRAM 109.5 (`test-plan-before-code/bits/reuse95.bit`).
    Worst paths: CPU `EX_MEM r_result` → `EX reg_cmp_op`, GEMM `xv` fanout.
  - **Board.** 5/5 PASS, 56,166,338 cycles (11,190,964 / 11,118,047 /
    11,213,894 / 11,279,973 / 11,363,460), **591 ms**: −96 K per sample
    (less than the 0.2 M estimate: these passes are also bound by writes).
- Round 38 (EWISE chain mode, exp/ln-chain, merged to main).
  - **Why.** Round-37 profile, LayerNorm R = 125 per call: xs 33.4 K, y
    37.2 K cycles. Both passes are bound by memory: xs writes 64 KB that y
    reads back. Estimate about 28 K per call, about 0.42 M per sample.
  - **RTL (`npu_ewise.v`).** Flag 9:
    - The first step runs on the add stream (`cs_row`) and writes only to
      the x buffer.
    - The second step runs on the second stream (`sq_row`). It starts once
      `xr_cnt > sq_row` (the xs row is in the buffer) and the C row is
      loaded.
    - Lane changes: `s2_b` comes from the C buffer, s7 uses the sum in
      phase 2, and s5 uses products only in phase 1.
    - Y segment addresses come from `sq_rowaddr`.
    - The table request is 8M bytes; entries M and above go to `ctab_ram`.
    - Per row the request generator now issues A, B (reused if equal), then
      C on tag T.
    - The C buffer has 4 slots of 512 words (2 BRAM36).
    - The LUT is 4096 B.
  - **Software.** `NpuEwise` has `chain`, `c`, `c_len` and `c_const`.
    `layer_norm.cc` Prepare builds the 1024-entry LUT (the LUTs of `kMulXs`
    and `kAddY`) when row sharing is on. `row_t` now follows `row_rg` in
    scratch, so the two form one table. `-DNPU_DISABLE_LN_CHAIN` turns the
    chain mode off.
  - **Checks.**
    - hw_sim: 10 new chain cases (all three first-step modes, A broadcast
      and stride 0, odd sizes and alignment, 1, 256 (two cases) rows, 2048
      and 1 columns). The TB memory is now 8 MB (the 4 MB image was full),
      and the coherence line index was widened to match. 79/79 with STALL 0
      and 1.
    - `compare_models.sh 100`: IDENTICAL, golden 5/5. The chain path was
      checked to run (temporary counter, removed).
  - **Build (fresh clone of ffd42db).** WNS −0.008 ns (1 endpoint), WHS
    +0.009 ns; LUT 52,389 (82.6%), BRAM 111.5
    (`test-plan-before-code/bits/chain95.bit`). Failing path: CPU D-cache
    `idx_alt_reg` → `dcache_data_vld_o_reg` (13 levels, 71% route). This is
    the same D-cache path that was worst in round 36.
  - **Board (measurement only, the bitstream misses timing).** 5/5 PASS,
    54,188,560 cycles (10,795,143 / 10,724,320 / 10,804,343 / 10,881,378 /
    10,983,376), **570 ms**: −0.40 M per sample, as estimated.
  - **Open.** To be usable it needs WNS ≥ 0 from a fresh clone. Options:
    1. Trim NPU area (e.g. drop the separate `ctab_ram`).
    2. Shorten the D-cache `dcache_data_vld_o` path (CPU microarchitecture,
       allowed).
    3. Accept that it is 8 ps short and keep round 37.
- Round 38b (timing fixes for round 38, exp/ln-chain-t, merged to main).
  - **Rules.** The spec only requires "Your slacks must be non-negative".
    The TA answer of 12/03 (`docs/TA_QA.md`) allows CPU microarchitecture
    changes, including pipeline and cache. Neither change touches mcycle,
    AXI, the memory map, `.xdc` or `build_SoC.tcl`. Added to README.
  - **Step 1 (`64a289c`).**
    - `dcache_data_vld_o` is now fed from `data_vld_f`. Its early terms are
      `dv_x` (IDLE, flush/writeback, no walk), `dv_z` (IDLE, read/write
      request) and `dv_y` (the rest). Only `match0/1` and `dty_0/1` come
      late.
    - EWISE `mq_addr` uses one adder.
    - Fresh clone: WNS −0.199 ns. The worst path moved to tag compare →
      `ns == IDLE` → `idx_cpu_w0/w1`, plus a CPU EX branch → redirect path
      at −0.036 ns (placement noise).
  - **Step 2.**
    - `idx_cpu_w0/w1` take `ns_idle_f`, written the same way. The check
      enumerated 8,126,464 combinations of state and inputs.
    - Fresh clone: **WNS +0.240 ns**, WHS +0.004 ns, LUT 52,355
      (`bits/chaint95.bit`).
  - **Board.** golden 5/5, 54,184,551 cycles, **570 ms**. `cpu_stress`
    STRESS_MATCH. `rerun_test.sh` RERUN_OK (4 runs, all 5/5, 570 ms).
    hw_sim 79/79 with STALL 0 and 1.
- Profile of main ddd3589 (570 ms, 2026-12-12, `chaint95.bit`, `OP_PROFILE`,
  sample 1; log `logs/runs/final_prof_main_ddd3589.log`). Docs only, no
  design change. TOTAL 10.74 M; FULLY_CONNECTED 38 calls 7.79 M (73%, NPU
  7.67 M), AAML_LAYER_NORM 17 calls 1.96 M (18%, NPU 1.47 M, cache 0.11 M,
  CPU ≈ 0.38 M), HEAD_BMM 0.45 M, ATTN_PRE (with softmax) 0.30 M,
  UNIFORM_ATTN 0.17 M, GATHER 39 K, STRIDED_SLICE 12 K, TANH 12 K,
  DEQUANTIZE 6 K. NPU busy 10.04 M (93%), cache 0.16 M, CPU-only ≈ 0.55 M;
  EWISE 170 calls, 0 fallbacks. The docs' 657 ms profile tables were
  replaced by this one.
- Round 39 (LayerNorm middle steps chained, Q/K/V share X, exp/ln-qkv).
  - **Why these targets.** Profile of main ddd3589 (entry above, sample 1,
    10.74 M): FC 7.79 M, LayerNorm 1.96 M (CPU ≈ 0.38 M). LayerNorm steps
    (separate `STEP_PROFILE` run of main, 15 R = 125 calls, per call): fused
    ADD + SQD row sums 41.7 K, dedup 18.7 K (all CPU), rg 4.0 K, ms 12.0 K,
    t 11.3 K, chained xs + y 42.4 K. ms and t are two write-bound passes over
    k2 rows with ms written and read back. The Q, K and V projections of the
    two non-uniform layers read the same input, but V's FC ran after Q·Kᵀ and
    the score chain, and every GEMM reloads X (about 18 K cycles for
    125×512). Estimates: ms + t ≈ 0.15 M, X reuse ≈ 0.07 M per sample.
  - **Spec check.** NPU RTL and our kernels are ours to change; moving an
    op in the execution order is an offline graph rewrite that is exact for
    any input (TA 12/07: graph rewrites, deleting / reordering ops,
    merging Q/K/V are allowed if they can be done); no CPU, AXI, memory map,
    clock, `.xdc` or `build_SoC.tcl` change.
  - **GEMM `X_KEEP` (`npu_gemm.v`, flag 4).** The request generator skips
    the X requests and the loader starts with X complete (`lx_rows = M`); the
    X banks are written only by GEMM X loads, so they hold the last X read.
    Driver (`npu.cc`): a GEMM sets the flag when the last GEMM that read X
    had the same X address, row stride, M and K, in the same clean epoch,
    and no declared CPU store, EWISE / ROWOP launch, raw GEMM launch
    (`npu_gemm_launch`, HEAD_BMM) or GEMM writing over its X came in
    between. Model pass 10 (`pass_order.cc`) moves an FC whose data input an
    earlier FC reads (other inputs constant) to right after that run of FCs:
    2 FCs move (the V projections); `--no-fcorder` gives main's model byte
    for byte. Host sim: 10 X_KEEP launches per sample (4 Q/K/V, 6 second
    column blocks of the uniform-attention context GEMM, whose X row does
    not change). The C model keeps its own copy of the X banks, so a wrong
    reuse would change the outputs.
  - **EWISE `C_ONCE` (`npu_ewise.v`, flag 10, chain mode).** Only row 0's C
    row is requested; the compute stage reads C buffer slot 0 and waits for
    one loaded C row. LayerNorm (`layer_norm.cc`): t = SUB(β, MUL(m, rg))
    for the k2 distinct pairs in one chained launch: first step the MUL's
    LUT and requant (ms stays on chip), second step LA2 = the SUB's LB
    (negated input-2 table, indexed by ms) and LB2 = its LA (β table): the
    EWISE SUB is an ADD of the two table values, so swapping the tables
    gives the same integer sum, then the SUB's requant. β is the C row,
    read once. `-DNPU_DISABLE_LN_CHAIN_T` keeps the two launches.
  - **Dedup.** A temporary probe (dedup loop run twice, not committed): about
    18.4 K cycles cold, 11.4 K warm per call, so about 7 K is D-cache misses
    and about 90 cycles per row is instructions (memory instructions are not
    issued back to back on this CPU). Now a pair entry holds stamp, key and
    index in one word (one load per probe instead of two; 8-bit stamp,
    indices fit in 8 bits since R ≤ 256), the hash uses shifts instead of a
    multiply, and the row tables live in a static array (they tend to stay
    cached from one LayerNorm to the next; `npu_note_cpu_write` drops their
    known-clean records after each fill, so every launch cleans them).
  - **Checks.** hw_sim: 6 X_KEEP cases (the keep case's X_ADDR points at
    other data, so a reload is caught: Q/K/V-like chain of three, odd sizes
    and alignment, transposed and plain mode after packed) and 5 C_ONCE
    chain cases (other C entries point at other rows): 90/90 with STALL 0
    and 1. `compare_models.sh 100`: IDENTICAL (after each step), and with
    `-DNPU_DISABLE_LN_CHAIN_T` too. `rerun_test.sh`: RERUN_OK (4 runs, all
    5/5, 557 ms; no CPU change, run because the X banks keep their contents
    across programs and only the driver's record is reset).
  - **Build (fresh clone of 463d539; the later commits change no RTL).**
    WNS +0.151 ns, WHS +0.007 ns, LUT 54,492 (85.9%), BRAM 111.5, DSP 240
    (`test-plan-before-code/bits/r39_95.bit`). Main: +0.240 ns, 52,355 LUT.
  - **Board.** Chains and X_KEEP: 5/5 PASS, 53,207,519 cycles, 560 ms;
    profile sample 1 10.57 M (LayerNorm 1.84 M, FC 7.74 M). With the dedup
    change: 5/5 PASS, 52,969,727 cycles (10,560,218 / 10,506,664 /
    10,570,201 / 10,633,175 / 10,699,469), **557 ms**. LayerNorm steps
    after (step run, per R = 125 call): dedup 16.0 K, ms + t 14.8 K.
- Round 40 (GEMM X fanout, exp/xv-fanout, timing only).
  - **Why.** Round 39 met 95 MHz with only +0.151 ns. The worst path was
    `g_row[13].xv_reg[8]` → `g_mac[4].u_mac/u_dsp/B[12]` (0 logic levels,
    9.4 ns of route), the second `xo_reg` → `xv_reg` (+0.263 ns, 9.0 ns of
    route). Each row's 9-bit `xv` fed 8 DSP B inputs (BREG = 1) and 8
    wrap-counter XORs; one `xo` fed the adders of all 25 rows. The same
    `xv` path was +0.327 ns in round 38b and is named in round 37, so it is
    a placement weak spot (DSPs at 100%, a row's DSPs are spread), not new
    logic. Round 39's GEMM also came out at 16.6 K LUT / 13.7 K FF against
    14.4 K / 15.5 K before, for a 10-line change: synthesis and placement
    moved as a whole.
  - **Change.** Per row: `xo_r <= xo` (xo only changes at a GEMM's start,
    X is first used after the first W group, so one cycle of delay changes
    nothing) and `xv_lo`, `xv_hi` both `<= sbyte(xrd, sel1) + xo_r`; DSPs
    0–3 and their XORs read `xv_lo`, DSPs 4–7 `xv_hi`. All three carry
    `(* keep = "true" *)`.
  - **Result.** Fresh clone (`fc_xv`, commit 825284d): WNS +0.335 ns, WHS
    +0.007 ns. Worst path now CPU `LDQ/count` → EX forwarding select
    (+0.335); next GEMM `v3` → DSP `CEP` (+0.338); `xv_lo` → DSP B +0.376.
    GEMM 14.5 K LUT / 14.2 K FF (+450 FF = 25 rows × 9 bits × 2 copies, so
    the copies survived). Whole design 52,482 LUT (82.8%), 51,432 FF.
  - **Checks.** hw_sim 90/90 with STALL 0 and 1. Board (`bits/xv95.bit`):
    5/5 PASS, 52,970,317 cycles, 557 ms (round 39: 52,969,727).
    `rerun_test.sh`: RERUN_OK (4 runs, all 5/5, 557 ms).
  - **Measured but not done (LayerNorm launch overhead).** Per-launch timing
    in a throwaway build (sample 1, 70 EWISE launches): each LayerNorm
    spends about 7.9 K cycles in software around its 4 launches. About
    3.7 K of it is writing back the CPU-written row tables (about 41 dirty
    lines at about 90 cycles each), which the NPU needs; the rest is
    400–700 cycles of fixed cost per launch. Software could save about
    10–35 K cycles per sample (0.1–0.3%), below the ±1% code-placement
    noise; the user chose not to do it. Log:
    `logs/runs/final_ewdbg2_9d88.log`.
- Round 41 (LayerNorm output into the GEMM X banks, exp/ln-xbank).
  - **Why (profile of main fd7f430, sample 1).** 10,527,314 cycles, FC
    7,736,021 (73%), LN 1,805,167 (17%). A throwaway build that logged every
    GEMM (`logs/runs/final_gdbg_fd7f.log`): 82 GEMMs take 8,183,718 NPU
    cycles against 5,906,152 at the DSPs' peak (400 MAC/cycle packed, 200
    plain), 72% DSP use. The idle time: waiting for X from DDR before the
    first group (about 0.85 M; 0.30 M of it in the 15 FCs whose X is the
    LayerNorm output just computed), m = 1 FCs limited by reading W (about
    1.0 M, AXI width is fixed), HEAD_BMM (0.43 M; 2 requants per cycle and
    per-head latency). The FFN 2 FC reads its X (the FFN 1 output, 0.51 M)
    too, but keeping it on chip needs about 25 more BRAM tiles (23.5 free).
  - **Change.** EWISE: flag 11 in chain mode sends each second-step output
    word (row order) to the GEMM X banks, bank r % 25 at (r / 25)·NW + word,
    through one register stage; the GEMM's X bank write port takes these
    words while it is idle (a mux in front of its existing write
    registers). Driver: `NpuEwise::x_bank`, used when rows ≤ 125, cols % 8
    == 0 and 25 ≤ cols ≤ 2048 (`npu_ewise_x_bank_ok`); after the launch
    `g_gemm_x` = {y, y_stride, epoch, rows, cols}, dropped by the same rules
    as a GEMM's record. LayerNorm sets it on its last launch except for the
    [CLS] layer's single row; `-DNPU_DISABLE_LN_XBANK` turns it off. C model
    and 16 new hw_sim cases (chain with the flag, then a GEMM with X_KEEP
    whose X_ADDR holds other data: 125×512, 125×2048 (last bank word 2559),
    37 rows with padded Y, C once + plain mode, transposed W; a GEMM without
    X_KEEP after it; a chain without the flag in between).
  - **Checks.** hw_sim 106/106 with STALL 0 and 1. Host sim 5/5;
    `NPU_MODEL_STATS`: 410 GEMMs, 125 X_KEEP (was 50), 75 X bank launches;
    with `-DNPU_DISABLE_LN_XBANK` 50 X_KEEP, 0 X bank. `compare_models.sh
    100` IDENTICAL, also with the flag off. Fresh clone (`fc_xb`, commit
    b024368): WNS +0.188 ns, WHS +0.007 ns; worst path GEMM `NG` →
    `d_gaddr` CE (drain, 10 logic levels). GEMM 16.2 K LUT (round 40: 14.5
    K; synthesis moved as a whole again, as in round 39), whole design
    54,399 LUT (85.8%). Board (`bits/xb95.bit`): 5/5 PASS, 51,837,369
    cycles (10,333,186 / 10,278,766 / 10,343,281 / 10,407,157 /
    10,474,979), 545 ms (main 557 ms, −2.1%). `rerun_test.sh`: RERUN_OK (4
    runs, 545 ms). OP_PROFILE sample 1: 10,292,093 (−235 K), FC 7,492,337
    (−244 K), LN 1,814,449 (+9 K). The saving per inference (about 0.23 M)
    is below the 0.30 M estimate (the estimate came from the X load time;
    probably part of it overlapped the first W group's load, not measured).
- Round 42 (timing only, exp/gemm-timing; for the FFN fusion below, which
  changes both places).
  - **Why (fresh clone `fc_xb` = round 41, 300 worst paths,
    `logs/timing_xb/paths300.rpt`).** Under +0.35 ns: the drain (+0.188
    `d_gaddr` CE, 32 paths; `hold_addr` +0.227, `hold` +0.253 (117), `dt`
    +0.293, `hold_g` +0.315, `d_rowaddr` +0.344), DSP B inputs +0.264 (26)
    and CPU → NPU `regs` +0.326. The drain path is `NG` → `dg == NG − 1`
    (CARRY4) → `d_nb` → `d_two` → `d_nseg` → `inflight + d_nseg <=
    seg_space` → `do_pop` → CE of about 200 FFs (10 levels, 9.76 ns). The
    DSP path is `xv_lo[8]` → `B[9]`: no logic, 9.31 ns of route; the sign
    bit drives B[8..17] of 4 DSPs plus 4 XORs (fanout 44).
  - **Change (`npu_gemm.v` only).** `d_lastg` holds `dg == NG − 1`: at
    start `ng_in == 1` (`ng_in` is NG's own formula), when a group ends
    `dg == NG − 2` (10-bit, as before; NG = 1 and dg = NG after the last
    group give the same value as the compare). `xv` is one register per
    DSP (`keep`), `xo` goes through 5 copies (`xo_g`, one per 5 rows) to
    each row's `xo_r` (X is first used long after start, as in round 40).
  - **Checks.** hw_sim 106/106 with STALL 0 and 1; with STALL 0 every
    case's cycle count equals round 41's (`logs/hwsim_t1_s0.log` vs
    `hwsim_xb_s0.log`). Fresh clone (`fc_t1`): WNS +0.353 ns, WHS +0.006
    ns. Drain `d_gaddr` +0.931 ns, the other drain registers and `xo_r`
    above +1.046 ns (not in the 300 worst), `xv` → B +2.455 ns. New worst:
    a row's control register (`creg[16]`, v4/f4) → its 8 DSPs' CEP / OPMODE,
    route only (33 of the 300); next ROWOP LUT RAMs and the CPU (+0.40 to
    +0.47 ns). LUT 54,399 → 52,847 (GEMM 16.2 K → 14.7 K: synthesis moved
    again), FF +1,398, BRAM and DSP unchanged. Board (`bits/t1_95.bit`):
    5/5 PASS, 51,838,035 cycles, 545 ms; `rerun_test.sh` RERUN_OK.
- Round 43 (BRAM only, exp/bram-trim, on top of round 42; frees BRAM for
  the FFN fusion below).
  - **Why.** Fresh clone `fc_t1` (`logs/timing_t1/util_hier.rpt`): 111.5
    of 135 tiles. Four buffers were sized for limits the model never
    reaches. A probe copy of the host model
    (`t1/tools/host_sim_probe`, removed afterwards; `logs/probe_run.log`)
    logged every launch over the 5 samples: EWISE (plain 90, LN fuse 85,
    chain 170) at most 125 rows × 512 cols, ROWOP 1000 × 125, GEMM N and K
    at most 2048. Unaligned rows do not need more words: the reader
    delivers ceil(len / 4) aligned words.
  - **Change.** EWISE `u_bufa` / `u_bufb` / `u_bufx` 1024 → 256 words,
    `u_bufc` 2048 → 512 (slot bits and word bits [6:0] into each RAM; the
    address registers keep their widths); ROWOP `u_buf` 1024 → 256; GEMM
    `u_bb0/1` 2048 → 1024 (n / 2 ≤ 1023). `npu.h`: `NPU_EW_MAX_COLS` and
    `NPU_RO_MAX_COLS` 512, `NPU_GEMM_MAX_N` 2048; every user already falls
    back to the CPU above the limit. `npu_copy_bytes` used n / 2048 rows
    without a rows check (needed n > 8 MB before, n > 2 MB with 512): it
    now checks rows ≤ 4095 and uses memcpy otherwise. hw_sim: the 2048-col
    cases are 512 now; new GEMM N = 2048 cases with bias, plain (case 21)
    and packed (case 22). (A first version of case 21 used a transposed W,
    which `npu_gemm_supported` rejects for N = 2048 (K would have to be ≤
    16); it failed and was replaced.)
  - **Checks.** hw_sim 108/108 with STALL 0 and 1, and round 42's RTL on
    the same tests gives the same cycles in every case
    (`logs/hwsim_r42rtl_newtests_s0.log` vs `hwsim_r43_s0.log`). Host sim
    5/5 with 410 GEMMs, 125 X_KEEP, 170 chains, 85 C once, 75 X bank (as
    round 42, so nothing went to the CPU); `compare_models.sh 100`
    IDENTICAL. Fresh clone `fc_r43`: BRAM 106 tiles (74 RAMB36 + 64 RAMB18;
    EWISE 4 + 4, ROWOP 0 + 1, bias 1 + 1), LUT 53,407, FF 52,942, DSP 240;
    WNS +0.141 ns, WHS +0.007 ns. Worst path GEMM `c_waddr[8]` → W bank 15
    ADDRB (no logic, 9.2 ns route; `c_waddr` drives the 16 W banks), then
    CPU EX/MEM +0.230, GEMM control → `wreg` +0.301, jtag_axi +0.350,
    control → DSP CEP +0.364. Board (`bits/r43_95.bit`): 5/5 PASS,
    51,846,665 cycles, 545 ms; RERUN_OK. The +8,630 cycles vs round 42 are
    the software build (the same build on round 42's bitstream: 51,848,113).
  - **Next.** Copy `c_waddr` (for example one copy per 4 W banks) to take
    the W bank address out of the worst paths; done in round 44 (one copy
    per bank).
- Round 44 (timing only, exp/waddr-fanout, on top of round 43).
  - **Why.** Round 43's fresh clone (`fc_r43`; reports from its routed
    checkpoint in `logs/timing_r43/`): worst path `c_waddr[8]` → W bank 15
    ADDRB, no logic, 9.205 ns route, +0.141 ns; 9 of the 300 worst paths
    were `c_waddr` (banks 15, 14, 12, 2, 3, 10, 0, 5: +0.141 to +0.942 ns).
    The register sat at SLICE_X12Y85–87 and the 16 W banks all over the
    chip (RAMB36 X0–X3, Y4–Y37; neighbouring bank numbers are not near each
    other, so one copy per 4 banks would not group close banks).
  - **Change (`npu_gemm.v`).** `c_waddr` removed; 16 copies `wa_cp[gc]`
    (keep, async reset 0), one per W bank's `.raddr`, each loaded with
    `sq_wbase + sq_k[11:2]` every cycle. No enable: in a cycle with
    `c_valid` = 1 the value and cycle are those of the old `c_waddr`; in
    other cycles the W word read is never used (the rows use `wreg` only
    under `v4` / `f4`, `c_valid` delayed). Dropping the enable also takes
    the copies off the `tile_ok` enable path (9 levels, +1.949 ns).
  - **Checks.** hw_sim 108/108 with STALL 0 and 1; STALL 0 cycles equal
    round 43's in all 108 cases (`logs/hwsim_r44_s0.log` vs
    `hwsim_r43_s0.log`). Fresh clone `fc_r44` (`logs/timing_r44/`): WNS
    +0.297 ns, WHS +0.008 ns; no `wa_cp` path in the 300 worst; `wa_cp` →
    bank +6.652 ns, into `wa_cp` +2.235 ns (hold +0.191 ns). New worst: CPU
    `npu_funct7_r` → NPU `regs` +0.297, CPU D-cache +0.321, AXI reader →
    `wb_wd` +0.412, a row's `f4` → DSP OPMODE +0.430. LUT 53,407 → 54,851,
    FF 52,942 → 53,567; already in synthesis (+1,356 LUT): the GEMM row
    capture (`g_cap`, about 8.9 K → 10.6 K LUTs) mapped differently, the
    copies themselves are 10 LUTs and 160 FFs (as round 42, where GEMM went
    16.2 K → 14.7 K for no logic change). BRAM 106, DSP 240. Board
    (`bits/r44_95.bit`): 5/5 PASS, 51,845,866 cycles (round 43 51,846,665),
    545 ms; RERUN_OK (4 runs, 545 ms).
- Round 45 (FFN 1 → FFN 2 on chip, exp/ffn-xbank, on top of round 44;
  option B' of the findings below).
  - **Profile first (main 6d13fb4, `bits/r44_95.bit`).** OP_PROFILE sample
    1 (`logs/runs/final_prof_main_6d13.log`): 10.29 M; FULLY_CONNECTED 38
    calls 7.49 M (72.7%, NPU 7.36 M), LayerNorm 1.82 M. GEMM trace
    (`logs/h8_gemm_trace.diff` on a throwaway copy,
    `logs/runs/final_gdbg_6d13.log`): FFN 2 (125×2048×512) 401,013 cycles,
    7 per inference; compute alone 160 tiles × 2048 = 327,680; its W stream
    about 266 K (the M = 1 2048×512 FC: 266,026). So about −0.49 M per
    inference if X stays on chip.
  - **X banks.** Each row's X bank gets region B (words 3072..4095, one
    RAMB36) next to region A (0..2559). The read word is the OR of the
    three RAMs, each RAM's output latch reset to 0 when the address selects
    another one (block RAM synchronous output reset; a prototype synthesized
    to 3 RAMB36 + 1 RAMB18, 34 LUTs, no FF, `proto_xbank/`), so the read
    path is no deeper than the old 2 to 1 mux: X bank → `xv` +0.702 ns
    (round 44) → +0.700 ns.
  - **GEMM.** `X_REGB` (flags[3], only with X_KEEP): the tile sequencer's X
    base is 3072. `Y_XBANK` (flags[4], only with X_REGB, packed): the drain
    keeps each row's bank (dr) and word (slot dp·ceil(N/4) + 4g, + 2 for
    the second segment) with the segment metadata, and at each segment
    writes word 0, then word 1 in the next cycle if the segment has more
    than 4 bytes (no write past the slot for any N). The X bank write port
    takes it as a third source (no X load with X_KEEP; EWISE only while the
    GEMM is idle). The op waits for the last word before `done`.
  - **EWISE.** Chain `X_BANK_B` (flags[12]): the X bank writes start at
    3072.
  - **Driver (`npu.cc`).** `g_gemm_x[2]`: region A (X loads, Y_XBANK) and
    B (EWISE x_bank, which now always sets X_BANK_B). A GEMM keeps X from B
    if that record matches, else from A. With X from B, packed, N in the K
    range and ceil(M/25)·ceil(N/4) ≤ 2560 it sets Y_XBANK and records Y as
    region A's X. A GEMM's Y now drops every record whose X memory it
    overlaps (both regions). Q / K / V / FFN 1 all read B and set Y_XBANK;
    only FFN 2 reuses it. `-DNPU_DISABLE_FFN_XBANK` turns Y_XBANK off.
  - **Checks.** Host sim 5/5: X_KEEP 125 → 160 (+7 per inference), 95 from
    region B, 95 Y_XBANK (`logs/r45_host_stats.log`); `compare_models.sh
    100` IDENTICAL; the same model with and without
    `NPU_DISABLE_FFN_XBANK` gives identical outputs on 100 random inputs
    (X_KEEP 3200 vs 2500). hw_sim: 17 new cases (`gen_xregb`, 200–216:
    region A holding another X; chain into B → FFN 1-like with N = 2048
    (all 2560 words) → K = 2048 X_KEEP on A; B untouched by A writes; a
    load then X_KEEP; Y_XBANK ignored in plain mode and without X_REGB; M =
    37 / 50 with N = 1001 / 1006), 125 in all, test memory 8 → 16 MB. The
    first run reported false coherence errors above 8 MB: the TB indexed
    its line table with `coh_line[17:0]` (written for 8 MB); fixed to
    `coh_line & (NLINES - 1)` and rerun: 125/125 with STALL 0 and 1
    (`logs/hwsim_r45_s{0,1}.log`, 110 min each); with STALL 0 the 108
    old cases take the same cycles as round 44, case 110 (the N = 2048
    Y_XBANK) 332,048.
    Fresh clone `fc_r45` (`logs/timing_r45/`): WNS +0.275 ns, WHS +0.007
    ns; worst CPU EX `pc_valid` → I-cache FSM, then a row's `upd3` → DSP
    CEP +0.331; X bank → `xv` +0.700, X bank write port +1.092, drain words
    `dx_*` +1.843. BRAM 131 / 135, LUT 53,746 (84.8%), FF 55,970. Board
    (`bits/r45_95.bit`): 5/5 PASS, 49,544,555 cycles, **521 ms** (main 545
    ms, −4.4%); RERUN_OK (4 runs, 521 ms). GEMM trace
    (`logs/runs/final_gdbg_r45.log`): FFN 2 336,951 cycles (−64 K each),
    FFN 1 and Q / K / V unchanged.
- Round 46 (LayerNorm CPU part, exp/ln-rest, software only, on c2c998f).
  - **Profile first (main c2c998f, `bits/r45_95.bit`).** OP_PROFILE
    sample 1 (`logs/runs/final_prof_main_083b.log`, same software): 9.84 M,
    LayerNorm 17 calls 1.81 M (NPU 1.37 M, cache 0.11 M, CPU about 0.33 M).
    STEP_PROFILE (`logs/runs/final_steps_main_c2c9.log`, 15 R = 125 calls):
    ADD + m + SQD 41.1 K, dedup 16.1 K (all CPU, 0.24 M = 2.5%), rg 4.4 K,
    ms + t 14.9 K, xs + y 42.2 K; the cache column (row table write-back)
    1.0 + 1.8 + 3.0 K. Each STEP mark costs about 220 cycles.
  - **Change.** In the dedup loop, the previous row's key, r and its two
    row table values are kept: a row with the same (m, r) stores them and
    goes on, a row with the same r skips the r_slot lookup. A lookup of an
    existing entry changes no table, so k1, k2, ur, um and all row tables
    are the same. Host statistics (5 samples, 75 calls): of 124 neighbours,
    21 have the same pair and 90 the same r on average.
  - **Checks.** A throwaway host program ran the old and new loops side by
    side on 301,008 calls (all rows equal, all different with r
    alternating, R = 1, one hash chain, BERT-like random with runs; the
    8-bit stamp wraps over 1,000 times): tables identical (a planted bug
    gave 299,110 mismatches). Host sim 5/5, `compare_models.sh 100`
    IDENTICAL. Board (`bits/r45_95.bit`): 5/5 PASS, 49,529,395 cycles
    (9,872,024 / 9,815,398 / 9,880,927 / 9,943,971 / 10,017,075), 521 ms;
    round 45 49,544,555. Dedup per call 16.1 K → 14.7 K
    (`logs/runs/final_steps_r46.log`), so about −21 K per sample; the
    5-sample total moved by −15 K, inside the code-placement noise.
  - **Why so little (probe, not committed).** Touching each line of the
    dedup's data before the loop (`logs/runs/final_probe_touch.log`, per
    call, marks included): sums 2.0 K (16 lines, written by the NPU, all
    miss), dedup tables 2.1 K, row tables 1.4 K, r_direct 1.1 K, ur / um
    1.0 K; the loop itself then still takes 10.8 K, about 85 cycles per row
    for about 35 instructions. So the CPU part is instruction-bound on this
    core; software can take off a few per cent of it at most.
  - **Result.** Not merged: no latency gain. Removing the dedup's CPU time
    needs the NPU to do it (row → (m, r) → pair index tables in hardware,
    a small hash table in BRAM; est. up to about 0.2 M per sample with the
    row table write-back, BRAM 131/135), which is outside this round.
- Round 47 (LayerNorm row dedup in the NPU, exp/ln-hwdedup, on round 46).
  - **Why.** Round 46 showed the CPU dedup is instruction-bound (10.8 K
    per R = 125 call with warm data, 14.7 K in all, 15 calls per sample,
    plus the row table write-back in the cache column): only hardware can
    remove it. Profile of main c2c998f as in round 46.
  - **Hardware (`npu_ewise.v`, flag 13, only with flag 8, M ≤ 256).** The
    LUT load grows to 1600 words: U at words 1280–1535 (int32, sorted),
    Vr at 1536–1599 (bytes). Each SQD row's {m, s} goes into a 4-entry
    FIFO (SQD row r waits until row r − 4 has left it). The dedup FSM
    (SRCH: 8 compare steps over U; RV: Vr; RL: r table lookup, a direct
    256-entry table with valid bits; PR: probe the pair table, 512 slots,
    hash (key ^ key >> 7) & 511, linear probing, never full since M ≤
    256; ST: store the row's two offsets) gives each row ri, pi and the
    offsets ri·N, pi·N (adders, no multiplier). After the last row a
    writer FSM emits the D block in 8-byte segments when the write engine
    has room: row_rg = A + ri·N, row_t = B + pi·N, pair_rg = A + ri(pair)·N
    (β from k2 on, to the even word count), ur and um (zero past k1 /
    k2), k1, k2. Registers: D in K (9), A in W_OFF (12), B in 23, β in 24.
    The op ends when the writer is done.
  - **Software.** `BuildRSteps` turns `r_direct` into U / Vr (fails, and
    the CPU dedup stays, if there are more than 255 steps or the table
    does not cover the whole reachable sum range) and checks every s in
    [lo, hi] plus points outside it. Eval passes the D block buffer
    (`g_ln_dd`, invalidated after the op), reads k1 / k2 and calls
    `TailFromTables` with the NPU's tables. The D block uses
    `sizeof(uintptr_t)` words (4 on the board, 8 in host sim, where the C
    model writes it the same way). `-DNPU_DISABLE_LN_HWDEDUP` turns it off.
  - **Checks.** Host sim 5/5 ("LN dedup 85": all 17 LayerNorms per
    sample); a throwaway check compared the model's D block with the CPU
    dedup on 1,700 calls (`-r 100`): 0 differences; `compare_models.sh
    100` IDENTICAL with the flag on and off. hw_sim: the cfg format is now
    32 registers per case; 13 new cases (`gen_lnd`): one pair (k1 = k2 =
    1); M = 256 with 256 pairs (N = 64 and 512, largest offsets); M = 1
    after the full tables (stale ur / um masked); odd M and N with A + off
    wrapping 32 bits; keys built to hash to two slots (longest probe chain
    86); N = 8 and 5 (FIFO back-pressure); U all INT32_MAX, all INT32_MIN,
    and s outside the breakpoints. `logs/hwsim_r47_s{0,1}.log`: 138/138
    with STALL 0 (old 125 cases same cycles as round 45) and with STALL 1 (113 and 115 min).
    With STALL 1 the old cases' cycles differ from round 45 only because
    the TB draws `$random` every cycle and each case now writes 16
    register pairs instead of 12. Cost on the NPU: 125×512 35,090 → 36,081
    cycles (LUT +1.6 KB, D block 1.6 KB).
  - **Timing and resources** (`logs/timing_r47/`). Fresh clone, built
    twice (`fc_r47`, `fc_r47b`): WNS +0.136 ns, WHS +0.008 ns both times.
    Worst path in the smartconnect read FIFO (`r_payld_fifo` → `mesg_reg`,
    route 9.1 of 10.1 ns), not in the NPU: placement pressure from the
    LUT count (53,746 → 56,601, 89%; EWISE 4,535 → 7,239, LUTRAM 558 →
    1,514; FF +1,216). BRAM 131 and DSP 240 unchanged.
  - **Board** (`bits/r47_95.bit`). 5/5 PASS, 48,222,162 cycles (9,614,329
    / 9,563,694 / 9,623,584 / 9,674,416 / 9,746,139), **507 ms** (main 521
    ms, −2.7%); RERUN_OK (4 runs, 507 ms). STEP (`logs/runs/final_steps_r47.log`;
    the mark names in step_sum are shifted by one on this path, compare
    totals): R = 125 per call 118,175 → 104,453 cycles, CPU 21,094 →
    9,891, cache 6,584 → 3,438, NPU 90.5 K → 91.1 K.
  - **Risk.** WNS halves (+0.275 → +0.136 ns). Builds of the same commit
    reproduce it, but any later RTL change may move it by ±0.3 ns.
- Findings 2026-12-14 (measurement only, not implemented): where
  `AAML_UNIFORM_ATTN` spends its time. Board probe on main dbce27f's code
  (throwaway copy `probe_ua`, `logs/runs/final_uaprobe.log`; built with
  `NPU_DISABLE_GEMM_POUTER` so the variants take the normal path; the op
  itself never uses P_OUTER).
  - Per inference 172 K cycles (1.8%; `logs/runs/final_prof_r49.log`): 6
    calls of about 28 K. The softmax row costs nothing at run time: the
    mask is constant (`p_fixed`), so Prepare computes it. Each call is two
    GEMMs 1×125×256 (W transposed: V with a 512-byte row stride), about
    13.5 K each including the driver and cache maintenance, plus about 1.1 K.
  - One GEMM, NPU only (launch without cache work): 12.5 K; with
    `npu_gemm` (cache work, driver) 13.4 K, so about 1 K is the driver and
    cache. Against N: N = 8 2.44 K, 64 3.79 K, 128 6.47 K, 256 12.47 K;
    K = 25 2.84 K. W rows 256 bytes apart (contiguous) take the same as 512
    apart (12,470 vs 12,471): the stride does not matter.
  - So one GEMM is reading V's 32 KB (about 8.2 K, about 3.9 B/cycle), then
    the compute (32 groups × 125 cycles = 4 K, which waits for the whole W
    in trans mode), plus about 0.3 K fixed. N 128 → 256 adds 6.0 K: 16 KB
    more to read (4.1 K) and 16 more groups (2 K).
  - Earlier docs said "mostly fixed cost"; that was wrong.
  - Ceiling of what is left: overlapping the compute with reading V, at most
    about 48 K per inference (0.5%; in trans mode every group needs all 125
    rows of V, so this needs an accumulate-as-rows-arrive path in the
    GEMM); the driver, cache work and the second launch, about 18 K (0.2%;
    N = 512 in one launch exceeds the transposed W buffer, 1,024 words).
    Reading V's 64 KB cannot be avoided: a V projection that writes Vᵀ
    would turn its write-back into scattered 1-byte writes.
- Findings 2026-12-14, LayerNorm last step (measurement only, not
  implemented): is the last chain launch (`x·rg` + `xs + t`, with
  `X_BANK`) bound by reading x? The idea was to keep x on chip (in the X
  bank) so this launch does not read it from DDR. Board probe on main
  f21b07f's code (throwaway copy `probe_ua`, `-DLN_PROBE`,
  `logs/runs/final_lnprobe.log` and `final_lnprobe2.log`, 1 sample, both
  runs PASS). In each of the 15 R = 125 calls, the real launch ran first,
  then the variants wrote into scratch `c`, and the real launch ran again
  last to restore y and the X bank. Per call (average over the 15 calls,
  range in brackets):
  - Real chain: 39.8 K (36–50 K). A second run of it (warm cache) takes
    the same, so the driver and cache work are small. Without `X_BANK`
    it is 0.15 K less.
  - The same chain with A stride 0 (one x row for all rows, read once:
    no x stream): 35.9 K (35.3–36.4 K). This does not depend on how often
    the rg row (1–111 changes) or the t row (29–124 changes) changes.
  - Single-step launches: write 64 KB and read almost nothing (`r·γ`
    over R rows) 27.8 K (2.3 B/cycle); `x·rg` read and write 32.4 K;
    `x·rg` read only (no Y, row sums) 26.1 K (22.9 K with one rg row, 34 K
    with 100 or more rg row changes).
  - Why about 36 K without x: in chain mode both steps share EWISE's single
    issue slot (one quad of 4 elements per cycle, `npu_ewise.v`
    `can_issue` / `sel_sq`). One row of 512 takes 2 × 128 issue cycles, so
    the floor is 125 × 256 = 32 K. The first launch (`LN_FUSE`: ADD
    interleaved with SQD) issues the same way, so its 38 K is probably
    bound the same way (not measured).
  - The calls above 40 K (4 of 15) are the ones with 71–111 rg row
    changes. There the reads of x, the rg rows and the t rows (up to
    1.5 KB per row) exceed DDR read bandwidth.
  - Conclusion: keeping x in the X bank saves at most chain minus the
    no-x variant, about 4.4 K per call × 16, about 70 K per inference
    (0.7%), and only on the calls with many rg row changes. It needs a new
    X bank read path into EWISE and space next to region A / B. Not worth
    it. The real limit is the shared issue slot. Issuing both steps in the
    same cycle would bring this launch to about the write bound (about
    29 K) and maybe shorten the first launch too (estimate 1–2%, not
    measured). It needs four more requant lanes, about 16 DSPs; DSPs are
    240/240, and LUT multipliers would take LUT from 90% to over 95%.
    This is an architectural trade-off for the user to decide.
- Round 49 (HEAD_BMM write-back and load overlap, exp/hbmm-pouter, on main 9c81672).
  - **Profile first.** main 9c81672 runs the round 48 code (later commits
    only touched docs), so the round 48 board profile is main's
    (`logs/runs/final_prof_r48.log`, sample 1, 9.53 M): HEAD_BMM 445,092
    (NPU 430,186). Split (round 48 notes, `logs/runs/final_hbprobe.log`):
    Q·Kᵀ 15.5 K per launch, of which 2.1 K wait for all of X and then the
    write-back of short unaligned 8-byte segments (about 6.2 cycles each);
    P·V 12.1 K, of which 6.3 K load X and W before any compute.
  - **Change (`npu_gemm.v`, driver).** New flag `P_OUTER` (flags[5]), only
    in plain mode without bias or X_KEEP and with N ≤ 128 (else ignored);
    `npu_gemm_launch` (HEAD_BMM only) sets it when also
    ceil(N/8)·ceil(K/4) ≤ 1024 (`-DNPU_DISABLE_GEMM_POUTER` turns it off).
    - Requests: W first, all of it (normal W now kept whole too, group g at
      g·KW, base `lw_gb`), then X. Tiles pass-outer, group-inner; tile
      (p, g) waits for all of W and X rows up to 25(p + 1).
    - Drain order (p, g, r). Requantized segments go to a pass buffer, the
      two bias banks as 1024 × 64 bit (entry {p[0], r, g}; no bias in this
      mode). The drain pops a row of pass p only once the emitter has read
      pass p − 2.
    - Emitter: rows in order, group by group, a piece every second cycle,
      once the row's last group is in the buffer. A packer keeps one open
      aligned word and sends it when byte 7 is filled, or as a partial
      segment where the byte stream breaks (and at the end), so the writer
      gets aligned contiguous 8-byte segments and merges whole lines.
    - Bug found in the first sim: with one group (N ≤ 8) the emitter read
      an entry in the cycle the RAM wrote it (read-first: old data). The
      row-complete count now moves one cycle after the write.
  - **Checks.** hw_sim: 18 new cases after all older ones (Q·Kᵀ and P·V
    shapes with misaligned / padded strides; M = 1, 25, 26, 37, 76, 101;
    N = 1, 8, 9, 15, 127, 128 with NG·KW = 1024; Y rows not contiguous; the
    flag ignored with bias, in packed mode and with X_KEEP). Full runs
    (`logs/hwsim_r49_s{0,1}.log`, 117 and 119 min): 167/167 with STALL 0 and
    1; with STALL 0 the 149 older cases take the same cycles as round 48.
    (Run alone, the packed case read W banks never written in that run, X
    in xsim; in the full run they hold data, as on the board.) Host sim
    5/5 (driver flag only; the C model ignores the flag, results equal).
    In xsim, without a DDR model, Q·Kᵀ is 11.4 K (old 10.4 K, drain-bound)
    and P·V 8.4 K: the gain is in the board's write and load costs.
  - **Timing and resources** (`logs/timing_r49/`). Fresh clone `fc_r49`
    and `fc_r49b`: WNS +0.119 ns, WHS +0.009 ns both times (round 48:
    +0.315 ns). Worst path CPU `npu_funct7_r` → NPU `regs[23]`, route
    9.85 ns, not in the new logic (it was the worst path in round 44 too).
    LUT 57,252 (+840; GEMM 15.4 K → 16.0 K), FF 55,202, BRAM 131.5, DSP 240.
  - **Board** (`bits/r49_95.bit`). 5/5 PASS, 47,437,994 cycles (9,457,275 /
    9,407,310 / 9,466,412 / 9,517,790 / 9,589,207), **499 ms** (main 504
    ms, −1.0%); RERUN_OK (4 runs, 499 ms). OP_PROFILE sample 1
    (`logs/runs/final_prof_r49.log`): 9.43 M; HEAD_BMM 357,624 (NPU
    341,413), every other op as before.
- Round 48 (ROWOP: two rows overlapped, exp/rowop-overlap, on main d66e45d).
  - **Profile first (main d66e45d, `bits/r47_95.bit`).** OP_PROFILE sample 1
    (`logs/runs/final_prof_main_a3f0.log`): 9.59 M; HEAD_BMM 0.45 M, ATTN_PRE
    0.30 M (NPU 0.29 M). Split (hw_sim probe on a throwaway copy,
    `probe_attn`, and a board probe, `logs/runs/final_hbprobe.log`):
    - ATTN_PRE = one ROWOP softmax of 1000×125 per call, 145 cycles a row
      on the board and in hw_sim alike: WAIT 1.6, SUM 32, SUM drain 5,
      RECIP 43, OUT 63, all in series.
    - HEAD_BMM Q·Kᵀ (125×64×125, plain mode since w_off ≠ 0): 15.5 K on
      the board, 10.4 K in hw_sim; X load 2.1 K, then 780 cycles per
      8-channel group on the board against 515 in hw_sim (drain at 2
      values/cycle): every 8-byte segment is its own burst and its own
      coherence line, about 6.2 cycles each. A contiguous Y gives the same.
    - HEAD_BMM P·V (125×125×64, W transposed): 12.1 K; loading X and W
      6.3 K (52%), compute 5 K.
    - Options: ROWOP SUM / OUT overlap (about −74 K, no DSP), RECIP
      overlap too (another −50 K, needs a 32×32 multiplier: DSP 240/240),
      Q·Kᵀ write-back (up to −67 K, needs a new GEMM output order), P·V
      load / compute overlap (−29 K). Only the first was done.
  - **Change (`npu_rowop.v`).** The compute control is split into a front
    FSM (F_WAIT: row loaded, acc = 0; F_SUM; F_DRAIN: SUM pipeline empty;
    F_HAND: wait for the back) and a back FSM (B_IDLE: take acc, the row max
    and clz; B_RECIP: unchanged steps on the handed-over sum; B_OUT; B_RSW
    for ROWSUM). The front is at most one row ahead. Row buffer: 4 slots of
    128 words (row r in slot r % 4, prefetch while row < rows_done + 4,
    compared in 13 bits so M = 4095 cannot wrap) in two RAMB18 copies with
    the same writes; SUM reads one, OUT the other. The row max is kept per
    slot and per FSM (`mx_s`, `mx_b`). RECIP borrows lane 0's operand
    registers, so it starts only when OUT entries have left o1–o3; `sh` is
    now set together with `scale` at the end of RECIP, so the previous
    row's outputs still in o4–o9 keep their shift.
  - **Checks.** hw_sim: 11 new rowop cases generated after all older ones
    (so their data and cycles stay the same): M = 1, 2, 3; M = 4095 with
    N = 1 (softmax) and N = 2 (ROWSUM); N = 2 (one OUT pair), 4, 511;
    remap with 300 rows; ROWSUM through G; a 1000×125 softmax with padded
    strides. The 24 rowop cases alone: PASS with STALL 0 and 1. Full runs (`logs/hwsim_r48_s{0,1}.log`, 112
    and 114 min): 149/149 with STALL 0 and 1; with STALL 0 every non-rowop
    case takes the same cycles as round 47, and the 13 old rowop cases fewer
    (1000×125 144,578 → 110,613; 250×125 remap 36,641 → 28,176).
    Software, driver and C model are unchanged (same flags and results).
  - **Timing and resources** (`logs/timing_r48/`). Fresh clone `fc_r48`:
    WNS +0.315 ns, WHS +0.012 ns (round 47: +0.136 ns; its worst path in
    the smartconnect is gone after this placement). Worst path ROWOP
    `ll_i` → `lut_g3` LUTRAM write address, route 9.4 ns. A second fresh clone (`fc_r48b`) gives the same WNS / WHS. LUT
    56,412 (−189), FF 57,265, BRAM 131.5 (ROWOP 2 RAMB18), DSP 240.
  - **Board** (`bits/r48_95.bit`). 5/5 PASS, 47,880,246 cycles (9,546,424 /
    9,495,241 / 9,555,018 / 9,605,591 / 9,677,972), **504 ms** (main 507
    ms, −0.7%); RERUN_OK (4 runs, 504 ms). OP_PROFILE sample 1
    (`logs/runs/final_prof_r48.log`): 9.53 M; ATTN_PRE 228,176 (NPU
    221,872), every other op as before.
- Findings 2026-12-13 (implemented in round 45, option B'): FFN 1 → FFN 2
  on chip.
  - **Gain (estimate, from the GEMM trace of fd7f430,
    `logs/runs/final_gdbg_fd7f.log`).** No op sits between the two FFN FCs:
    FFN 1's output is FFN 2's input. Per inference, 7 FFNs have M = 125.
    FFN 2 (125×2048×512) takes 401 K NPU cycles against 328 K at the DSPs'
    peak; the 73 K gap is reading its 256 KB X (about 3.5 B/cycle). Its W
    stream (1 MB, about 269 K cycles) is below the compute time, so with X
    on chip it should reach about 328 K. FFN 1 (125×512×2048) takes 348 K;
    its 256 KB output write already overlaps compute, and round 41 removed
    its X read. Total about 0.5 M cycles per inference, about 27 ms for 5
    samples (545 → about 518 ms, −5%). Not measured; re-profile `main`
    first.
  - **Why BRAM blocks it.** Fresh clone `fc_xb`: 111.5 of 135 BRAM tiles
    used, 23.5 free (round 43: 106 used, 29 free, enough for one RAMB36 per
    row, option B' below); the 25 X banks use 62.5 (2.5 each, 2560 words).
    FFN 1's output (125×2048 = 256 KB) fits the X banks exactly. The
    problem is FFN 1's own input (125×512 = 64 KB, 640 words per bank): the
    GEMM runs group-outer, so every group reads all of X, and X must stay
    until the last group. No slot layout lets the output overwrite it, so
    the 64 KB needs its own storage, readable by all 25 rows at once. One
    RAMB36 per row is 25 tiles (1.5 more than free).
  - **Options.**
    - A (preferred): one buffer per 4 rows. A row uses one X byte per
      cycle, so a 32-bit word lasts 4 cycles and one read port can serve 4
      rows in turn (2560 words = 2.5 tiles per 4 rows): about 16 tiles
      (BRAM about 94%). The X read side changes from reading every cycle
      with a byte select to one read per 4 cycles into a register.
    - B: one RAMB18 per row plus 128 words of LUTRAM: 12.5 tiles and about
      1.6 K LUT (LUT 85.8% → about 88–89%).
    - B' (after round 43): one RAMB36 per row, 25 tiles of the 29 free
      (BRAM about 97%); no change to how rows read X, so less timing risk
      than A.
    - C: take BRAM from the CPU caches. Slows the CPU and touches CPU
      timing; not recommended.
  - **Other changes.** GEMM drain also writes FFN 1's int8 output into the
    X banks (it still goes to memory, as in round 41); LayerNorm 2's
    `X_BANK` targets the new buffer; driver, C model, hw_sim cases.
  - **Risk.** It changes the two tightest places of round 41: the X bank →
    DSP path (round 40) and the GEMM drain (WNS +0.188 ns then). Round 42
    raised both (+2.455 and +0.931 ns; WNS +0.353 ns).
- Findings 2026-12-09 night (not implemented):
  - **Padding skip is not exact for this model.** SUB(1, mask) has scale
    39.2 / zp 127, so mask 0 and mask 1 quantize to the same value (127). The
    attention mask has no effect, and padding tokens take part in every
    softmax. Skipping rows at or after the valid length would have halved
    the time for the public samples (lengths 12, 2, 20, 45, 125). Do not
    retry.
  - **Profile at 75 MHz** (sample 1, 20.9 M): FC 13.5 M (NPU 13.35 M), MUL
    2.2 M, ADD 1.5 M, MEAN 0.9 M, SUB 0.7 M, SQD 0.66 M, attention ops
    1.1 M. NPU busy 19.4 M; CPU-only 1.5 M.
  - **FC efficiency by shape** (trace, sample 0):
    - 125×512×2048: 97.1%.
    - 125×2048×512: 90.5%. The 69 K overhead per op is loading X (125×2048 B
      at 4 B/cycle).
    - 125×512×512: 90.1% (18 K of X load).
    - The m = 1 FCs (7× 512×512, 512×2048, 2048×512) take about 1.0 M in
      total and are bound by weight bandwidth (4 B/cycle over AXI).
  - **GEMM ordering.** GEMM runs group-outer (8 columns) and pass-inner
    (25 rows), and compute waits for all of X, so starting early would only
    overlap group 0 (about 10 K of 64 K). The real fix is to keep X on chip:
    an FFN1 → FFN2 fusion that writes FC1's output into the X banks would save
    about 0.45 M per sample (about 2%). Skipping the X reload for Q/K/V,
    which share one input, would save about 64 K per sample.
  - **4-lane EWISE.** In 4 of the 6 big LayerNorm passes one input is
    broadcast (1 B/elem read), so a 4-lane EWISE could run them at 4 elements
    per cycle. That would save about 1.1–1.3 M per sample (about 6%), but
    needs about 10 DSPs (14 are free): a decision for the user.
  - **LayerNorm rows repeat.** `rg = r·γ` has only 4–22 distinct rows out of
    125, and `m·rg` and `β − m·rg` have 11–81 (host simulation, sample 0).
    Using this needs a per-row B address in the consumer passes (`x·rg`,
    `+t`). First estimated at about 2%; done in round 17 for −3.8%.

# AAML2026 final project: rules for working in this repo

Sources: the course spec (nycu-caslab.github.io/AAML2026/project/final_project.html)
and TA answers on Discord (2026-12-02 to 12-07; full text in `docs/TA_QA.md`).
Design notes: `docs/NPU_DESIGN.md`.
Experiment log: `NOTES.md`.

## Read first

- Current status, commands and test tools: `docs/HANDOFF.md`. Before trying an
  idea, search `NOTES.md` for it: many ideas were already tried, some failed
  (rounds 24 and 26, for example), and the notes say why.
- **Before every optimization round, profile the current `main` on the board
  first** (`DEFS="-DOP_PROFILE -DMODEL_SAMPLE_LIMIT=2" UNTIL="npu_ln calls"
  bash tools/board/run_eval.sh <name>`, see `docs/HANDOFF.md` 6.1 and 8;
  about 4–5 min with an existing bitstream, plus 12–25 min for
  `tools/hw_build_only.sh` if there is none or `Platform/hw/` changed).
  Choose the target and estimate the gain from that profile, not from older
  numbers in the docs: the distribution changes after every merge. If the
  target op has several steps, time each step before changing it with
  `Platform/sw/project/step_profiler.h` (`STEP_*` macros, compiled only
  with `-DSTEP_PROFILE`; `layer_norm.cc` is the example) and sum the
  `[STEP]` lines with `tools/board/step_sum.awk`. Do that in a separate run:
  the printing lands inside the op, so an `OP_PROFILE` + `STEP_PROFILE`
  build overstates that op's `[PROF]` cycles. Put the profile's
  key numbers and the reason for the choice in the round's `NOTES.md` entry.
- **The basic score comes first.** Any failed basic item (a wrong output,
  negative slack, a clock that is not a 5 MHz step, a forbidden change) makes
  the whole project score 0. `main` is the submission (105 MHz, 272 ms,
  WNS +0.136 ns from a fresh clone, verified on the board and with all 271
  xsim cases in both STALL settings. Older versions: round 63, 437 ms,
  105 MHz, WNS +0.075 ns, commit ca07dda; round 49, 499 ms, 95 MHz,
  WNS +0.119 ns, commit 1b1f2c4). Never leave `main` worse or
  unverified; a faster but risky version stays on its branch.
- Several team members work on this repo, each possibly with their own
  assistant. Do not rewrite or revert other people's work on `main`.

## Files we may change

| Path | Allowed change |
|---|---|
| `Platform/hw/srcs/NPU.v`, new `Platform/hw/srcs/npu_*.v` | Anything; the NPU is ours. |
| CPU RTL (`Platform/hw/srcs/...` core files) | Microarchitecture (pipeline, caches, timing fixes, official RISC-V extensions). Not the `mcycle` / perf counter logic. ISA behavior must stay standard. |
| Block design | Only extra **non-AXI** ports for hardware coherence. |
| `Platform/sw/app/platform_config.h` | Only `PLATFORM_CLOCK_HZ`, in 5 MHz steps; run `make prog` after. |
| `Platform/sw/project/*` | Anything (our kernels, driver, helpers). |
| `Platform/sw/tflm_patches/**` | Copies of TFLM files we modify (e.g. `batch_matmul.h`, `fully_connected.h`, kernels used by this model). |
| `Platform/sw/project.mk` | Compile settings (`TENSOR_ARENA_SIZE`, `APP_DEFINES`, `APP_EXTRA_SRCS`). Gitignored: commit it with `git add -f`. |
| `Platform/sw/runtime/linker.ld` | Software memory layout only (the spec allows "adjust the memory layout"). State it in README. |
| `Platform/sw/app/tflm_runner.cc`, `Platform/sw/project/proj_menu.cc` | Only additions behind `#ifdef` or extra menu items. The default build must run inference exactly like the original. |
| Model `.tflite` / `.h` | Allowed if mathematically equivalent for any input. Commit both, and state the custom model/memory layout in README. |
| `tools/`, `docs/`, `NOTES.md`, `README.md`, `.gitignore` | Free. |

## Forbidden

- `Platform/hw/build_SoC.tcl` (do not modify at all).
- `.xdc` timing constraints.
- AXI: interface, data width, number of masters or slaves, slave device settings.
- The existing memory map.
- `mcycle` and other performance counter logic.
- A separate NPU clock domain.
- Any file under `tflite-micro/`. Copy it into `tflm_patches/` instead.
- The run/evaluation flow. `make prog`, `make run`, and the menu (`t`) must work as given, and golden checking must be untouched.

## Optimizations the TAs allow

The output must be bit-exact for **any** input, not just the 5 samples.

- Dynamic skipping based on input or quantization parameters. Example: a softmax whose output is constant.
- Fusing several ops into one kernel.
- Preprocessing in Prepare/AllocateTensors, such as reordering weights or tabulating requant. Note it in README.
- Offline graph rewrites of our own model.
- In the last layer, computing only the [CLS] row (query row 0 onward).
- Hidden tests use sequence length 125, and the mask is a run of leading 1s followed by 0s.

## Definition of done (every round)

1. All 5 golden tests PASS on the board (`make run`, menu `t`).
2. WNS ≥ 0, with an unmodified `build_SoC.tcl`, **from a fresh clone** of the
   branch (`tools/hw_build_only.sh` in the clone). The development tree's
   number is not reliable: Vivado regenerates the block-design files there,
   which changes placement (seen: +0.182 ns in the tree, −0.428 ns from a
   fresh clone). Builds also vary by about ±0.3 ns, so very small slack is a
   risk.
3. `PLATFORM_CLOCK_HZ` is a multiple of 5 MHz.
4. Only allowed files are changed. Check with `git diff --stat upstream/main`.

Extra checks, depending on what changed:

- RTL: `tools/hw_sim/vl/run.sh` (Verilator, about a minute) while working, then
  `tools/hw_sim/run_parallel.sh` (xsim without / with random AXI stalls, about
  3–4 h; the same as `run.sh 0` and `run.sh 1`) prints PARALLEL_PASS; add a
  case to `tools/hw_sim/gen_tests.cc` for new behavior.
- Op semantics, kernels or the model rewrite: `tools/host_sim/compare_models.sh 100`
  prints IDENTICAL; update the C model `tools/host_sim/npu_model.cc` with
  the RTL.
- CPU, caches, boot or clock: `tools/board/rerun_test.sh` prints `RERUN_OK`
  (program once, `make run` four times) and `tools/board/cpu_stress/run.sh`
  prints `STRESS_MATCH`.

## Git workflow

- `upstream` is the course template. `origin` is `git@github.com:oscar920101/AAML-2026-Project.git`, branch `main`.
- Do experiments on `exp/<name>` branches.
- Merge into `main` and push only if all 4 checks pass **and** total latency for 5 samples beats the current `main`. Otherwise abandon the branch and do not push it.
- Latency means wall-clock time: the `Time (... Hz): N ms` total for 5 samples, not cycles. A higher clock counts even if cycles go up.
- Commit messages are in Chinese and state what changed, the latency, the clock, and the slack.
- Record every round in `NOTES.md`, including failures and why they failed.
- Never force-push, and never change repo visibility.
- Ask the user before an architectural trade-off or anything that might violate the spec.
- Submission time is the last commit on `main`. Make no commits to `main` after **2026/12/24 10:00**. The repo must be public after the deadline, but the user does that.
- Several people push to `main`. Before merging, `git fetch`, merge the
  latest `origin/main` into your branch, and verify again (the four checks);
  then fast-forward `main` and push. If the push is rejected, fetch and
  repeat. Never force-push.
- **Never commit the block-design files Vivado regenerates in the working
  tree** (`Platform/hw/srcs/sources_1/bd/**`, `.bd` / `.xci`). Restore them
  with `git checkout -- Platform/hw/srcs/sources_1/bd` before committing.
  Stage files by name; do not use `git add -A` or `git commit -a`.
  The only allowed block-design change, the non-AXI coherence wires, is
  already committed.

## Pitfalls (from NOTES.md)

- Keep the D-cache `INIT` walk in `dcache_pro.v`. Without it a second
  `make run` without `make prog` crashes (round 28).
- Do not raise the clock above 105 MHz without several fresh-clone builds that
  all have clear margin. 110 MHz failed twice: by 0.48 ns
  (round 64b) and by 0.111 ns, in the CPU only (round 67).
- The CPU timing paths have little margin: a larger NPU can break CPU timing
  (load path D-cache → WB, EX redirect). When WNS drops, look at which
  paths fail in the timing report before changing the NPU further.
- After switching to a version that removed a file from `tflm_patches/`, run
  `make sw_clean` before `make run`: the build keeps the old patched copy
  (seen: `npu_copy_bytes was not declared` in `reshape.cc`). A fresh clone is
  not affected, and the bitstream stays.
- Only one program may use the UART at a time (`make run`, `screen`,
  `run_board.py`). Do not `killall vivado` in scripts while a build is running.
- Under WSL (usbipd) opening the UART does not always reset the board (no
  "SYNC"): open it again. That is the host, not the design.
- Code placement changes I-cache behavior: an unrelated change can move the
  total by about ±1%. Compare steady-state samples 1–4, and add per-node
  kernels to the hot list in `linker.ld`.
- New kernels that touch buffers the NPU reads or writes must follow the
  cache-coherence rules in `docs/NPU_DESIGN.md` section 4.

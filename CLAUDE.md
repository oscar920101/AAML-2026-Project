# AAML2026 final project: rules for working in this repo

Sources: the course spec (nycu-caslab.github.io/AAML2026/project/final_project.html)
and TA answers on Discord (2026-12-02 to 12-07). Design notes: `docs/NPU_DESIGN.md`.
Experiment log: `NOTES.md`.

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
2. WNS ≥ 0, with an unmodified `build_SoC.tcl`.
3. `PLATFORM_CLOCK_HZ` is a multiple of 5 MHz.
4. Only allowed files are changed. Check with `git diff --stat upstream/main`.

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

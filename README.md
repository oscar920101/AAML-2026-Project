# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

- **Build settings:** `Platform/sw/project.mk` is committed with `git add -f`.
  It sets `TENSOR_ARENA_SIZE := 8000000`, since the default 262,144 bytes is
  too small for this model. The model is the stock `bert_medium_int8.tflite`.
- **Clock:** 65 MHz (unchanged). `build_SoC.tcl` and the `.xdc` files are
  unchanged.
- **CPU change (timing only):** `Register.v` now writes the register file on
  the rising edge, with a write-through bypass, instead of the falling edge.
  The behavior is the same, and the half-cycle timing paths are gone.
- **Hardware cache coherence (block design + CPU D-cache):** the block design
  has three extra **non-AXI** wires from the NPU to the CPU
  (`coh_req_o`, `coh_line_o[26:0]`, `coh_ack_i`). Before the NPU's AXI
  writer writes a 32-byte line, it asks the D-cache (`dcache_pro.v`, new
  one-cycle `COH` state, taken only when the cache is idle) to invalidate
  that line. No AXI interface, master/slave count, memory map or clock was
  changed. In the `.xci` files of the two module-reference cells, Vivado
  also changed the AXI-Lite parameters' `value_permission` attribute
  (`bd_and_user` → `bd`). It did this by itself when the cells were
  refreshed, and every parameter value is the same as before.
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
  - ADD, SUB, MUL, SQUARED_DIFFERENCE, SOFTMAX and MEAN build the NPU's
    input-rescaling, exp and row-sum tables for their quantization
    parameters.
- **Design notes:** see [`docs/NPU_DESIGN.md`](docs/NPU_DESIGN.md).

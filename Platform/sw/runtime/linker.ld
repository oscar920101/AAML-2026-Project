/* sw/runtime/linker.ld */
OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
    DDR3_RAM (rwx) : ORIGIN = 0x60000000, LENGTH = 256M
}

_STACK_SIZE = 64M;
_HEAP_SIZE  = 64M;

SECTIONS
{
    .text : {
        . = ALIGN(4);
        _stext = .;
        KEEP(*crt0.o(.text.startup))
        *(.text.startup)
        /* Code that runs for every node during Invoke (NPU driver,
           interpreter loop, the kernels this model uses), kept together at
           the start of .text. Scattered, it conflicted in the 16 KB 2-way
           I-cache depending on unrelated code changes; placement even
           changed the NPU time of memory-bound EWISE ops (likely I-fetch
           traffic during WAIT). Grouping saved about 2% and removed the
           run-to-run sensitivity to code shifts. */
        *project/npu.o(.text .text.*)
        *project/npu_tflm.o(.text .text.*)
        *project/fast_*.o(.text .text.*)
        *project/self_attn.o(.text .text.*)
        *project/head_bmm.o(.text .text.*)
        *project/attn_pre.o(.text .text.*)
        *project/uniform_attn.o(.text .text.*)
        *project/layer_norm.o(.text .text.*)
        *app/perf.o(.text .text.*)
        *micro/micro_graph.o(.text._ZN6tflite10MicroGraph14InvokeSubgraphEi)
        *micro/micro_context.o(.text .text.*)
        *micro/micro_interpreter.o(.text._ZN6tflite16MicroInterpreter6InvokeEv .text._ZN6tflite25MicroContextGet*)
        *micro/kernels/kernel_util.o(.text .text.*)
        *micro/kernels/add.o(.text .text.*)
        *micro/kernels/sub.o(.text .text.*)
        *micro/kernels/mul.o(.text .text.*)
        *micro/kernels/mul_common.o(.text .text.*)
        *micro/kernels/squared_difference.o(.text .text.*)
        *micro/kernels/elementwise.o(.text .text.*)
        *micro/kernels/reduce.o(.text .text.*)
        *micro/kernels/reduce_common.o(.text .text.*)
        *micro/kernels/softmax.o(.text .text.*)
        *micro/kernels/reshape.o(.text .text.*)
        *micro/kernels/transpose.o(.text .text.*)
        *micro/kernels/batch_matmul.o(.text .text.*)
        *micro/kernels/fully_connected.o(.text .text.*)
        *micro/kernels/fully_connected_common.o(.text .text.*)
        *(.text .text.*)
        *(.gnu.linkonce.t.*)
        _etext = .;
    } > DDR3_RAM

    /* Model flatbuffer at a fixed address so that code changes do not move
       it (lets the dev upload script skip the unchanged 42 MB on re-runs). */
    .model 0x60400000 : {
        . = ALIGN(16);
        KEEP(*model_data.o(.rodata .rodata.* .srodata .srodata.*))
    } > DDR3_RAM

    /* rodata/data at a fixed address right after the model, so that code
       size changes do not move them (the NPU reads some driver constants). */
    .rodata 0x62C60000 : {
        . = ALIGN(4);
        _srodata = .;
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
        _erodata = .;
    } > DDR3_RAM

    .data : {
        . = ALIGN(4);
        _sdata = .;
        *(.data .data.*)
        *(.sdata .sdata.*)
        _edata = .;
    } > DDR3_RAM

    /* .bss at a fixed, 64 KB aligned address with the TFLM tensor arena
       first, so that code/rodata changes do not move the tensors. Their
       placement changes D-cache set mapping and AXI burst splitting, which
       made run-to-run comparisons of code changes noisy (about 0.3%). */
    .bss 0x62C80000 : {
        . = ALIGN(4);
        _bss_start = .;
        __bss_start = .;
        KEEP(*(.bss.*tensor_arena*))
        /* small-data .sbss must be zeroed too (it used to be an orphan
           section after __bss_end, left with whatever DDR contained) */
        *(.sbss .sbss.*)
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        _bss_end = .;
        __bss_end = .;
    } > DDR3_RAM

    .heap (NOLOAD) : {
        . = ALIGN(16);
        _heap_start = .;
        . += _HEAP_SIZE;
        _heap_end = .;
    } > DDR3_RAM

    _end = _heap_start;

    .stack (NOLOAD) : {
        . = ORIGIN(DDR3_RAM) + LENGTH(DDR3_RAM) - _STACK_SIZE;
        . = ALIGN(16);

        _stack_bottom = .;
        . += _STACK_SIZE;
        _stack_top = .;
        __stack_top = .;
    } > DDR3_RAM

    ASSERT(_etext <= 0x60400000, "code overflows into the fixed model area")
    ASSERT(_edata <= 0x62C80000, "rodata/data overflow into the fixed .bss")
    ASSERT(_heap_end <= ORIGIN(DDR3_RAM) + LENGTH(DDR3_RAM),
           "DDR3 RAM overflow: heap")
    ASSERT(_stack_top <= ORIGIN(DDR3_RAM) + LENGTH(DDR3_RAM),
           "DDR3 RAM overflow: stack")
}

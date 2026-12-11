// Per-step timing inside one kernel, for finding where an op's time goes.
// Only in builds with -DSTEP_PROFILE; otherwise every macro expands to nothing
// and the kernel compiles exactly as without them. Its own flag, not
// OP_PROFILE: the [STEP] lines are printed inside the op, so with OP_PROFILE
// too the op's [PROF] cycles include the UART printing (use the two flags in
// separate runs when the [PROF] numbers matter).
//
//   STEP_PROFILER(g_ln_steps);            // at file scope
//   STEP_BEGIN(g_ln_steps);               // start of the kernel's Eval
//   ... step 1 ...  STEP_MARK(g_ln_steps);
//   ... step 2 ...  STEP_MARK(g_ln_steps);
//   STEP_INFO(g_ln_steps, "R", rows);     // optional, up to 6 integers
//   STEP_END(g_ln_steps, "LN");           // prints one line per call
//
// Output, one line per call (the printing itself is not inside any step):
//   [STEP] LN R=125 k1=10 | 24229/21545/646 5855/0/0 ...
// Each field after "|" is one step: cycles / NPU busy cycles / NPU cache
// maintenance cycles (the counters op_profiler.cc reads). CPU time of a step =
// cycles - NPU - cache. Sum the lines of one sample with
// tools/board/step_sum.awk.
#ifndef STEP_PROFILER_H_
#define STEP_PROFILER_H_

#ifdef STEP_PROFILE
#include <stdint.h>
#include <stdio.h>

#include "npu.h"
#include "perf.h"

struct StepProfiler {
  static const int kMaxMarks = 16;
  static const int kMaxInfo = 6;
  uint64_t cyc[kMaxMarks], npu[kMaxMarks], cache[kMaxMarks];
  int n;
  const char* info_name[kMaxInfo];
  int info_val[kMaxInfo];
  int ninfo;
};

inline void StepMark(StepProfiler& p) {
  const int i = p.n < StepProfiler::kMaxMarks ? p.n++ : StepProfiler::kMaxMarks - 1;
  p.npu[i] = g_npu_busy_cycles;
  p.cache[i] = g_npu_cache_cycles;
  p.cyc[i] = perf_get_mcycle64();
}

inline void StepBegin(StepProfiler& p) {
  p.n = 0;
  p.ninfo = 0;
  StepMark(p);
}

inline void StepInfo(StepProfiler& p, const char* name, int value) {
  for (int i = 0; i < p.ninfo; ++i) {
    if (p.info_name[i] == name) {
      p.info_val[i] = value;
      return;
    }
  }
  if (p.ninfo < StepProfiler::kMaxInfo) {
    p.info_name[p.ninfo] = name;
    p.info_val[p.ninfo++] = value;
  }
}

inline void StepEnd(const StepProfiler& p, const char* tag) {
  printf("[STEP] %s", tag);
  for (int i = 0; i < p.ninfo; ++i) printf(" %s=%d", p.info_name[i], p.info_val[i]);
  printf(" |");
  for (int i = 1; i < p.n; ++i) {
    printf(" %u/%u/%u", (unsigned)(p.cyc[i] - p.cyc[i - 1]),
           (unsigned)(p.npu[i] - p.npu[i - 1]), (unsigned)(p.cache[i] - p.cache[i - 1]));
  }
  printf("\n");
}

#define STEP_PROFILER(p) static StepProfiler p
#define STEP_BEGIN(p) StepBegin(p)
#define STEP_MARK(p) StepMark(p)
#define STEP_INFO(p, name, value) StepInfo(p, name, value)
#define STEP_END(p, tag) StepEnd(p, tag)
#else
#define STEP_PROFILER(p) static_assert(true, "")
#define STEP_BEGIN(p) ((void)0)
#define STEP_MARK(p) ((void)0)
#define STEP_INFO(p, name, value) ((void)0)
#define STEP_END(p, tag) ((void)0)
#endif

#endif  // STEP_PROFILER_H_

#include "npu_tflm.h"

#include "npu.h"
#include "npu_util.h"

uint32_t g_npu_ln_calls = 0, g_npu_ln_fallbacks = 0, g_npu_lut_builds = 0;

// GATHER of whole rows from a constant table: one COPY launch of the LayerNorm
// engine, which reads row i at rows[i].
namespace {
alignas(32) uintptr_t g_gather_rows[NPU_LN_MAX_ROWS];
}  // namespace

bool npu_gather_rows_int8(const int8_t* table, int num_rows, int row_len,
                          const int32_t* ids, int n, int8_t* out) {
  if (!npu_ln_supported(n, row_len, true)) return false;
  if (!npu_is_model_const(table)) return false;  // rows could have dirty lines
  if (((uintptr_t)table | (uintptr_t)out) & 3) return false;
  for (int i = 0; i < n; ++i)
    if (ids[i] < 0 || ids[i] >= num_rows) return false;  // leave it to the stock code
  for (int i = 0; i < n; ++i) g_gather_rows[i] = (uintptr_t)(table + (size_t)ids[i] * row_len);
  npu_note_cpu_write(g_gather_rows, sizeof(uintptr_t) * n);  // drop stale clean records
  NpuLn e;
  e.a = table; e.a_const = true; e.a_rows = g_gather_rows;
  e.y = out; e.y_stride = (uint32_t)row_len;
  e.rows = n; e.cols = row_len;
  npu_ln(e);  // cleans the row table, prepares the output
  return true;
}

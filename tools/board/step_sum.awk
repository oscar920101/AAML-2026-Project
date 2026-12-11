# Sum the [STEP] lines that Platform/sw/project/step_profiler.h prints
# (-DSTEP_PROFILE builds) for one sample, per step.
#
#   tr -d '\r' < ../logs/runs/final_<name>.log | awk -f tools/board/step_sum.awk \
#       -v tag=LN -v sample=1 -v group=R \
#       -v names="rowsum_x mean_m sqd_rowsum mean_r dedup rg ms t xs y"
#
#   tag     which kernel's lines (default: all tags)
#   sample  0-based sample index; lines are counted per sample by the
#           "Cycles:" line that ends each sample (default 1, the first steady one)
#   group   info field to split the calls by, e.g. R=125 vs R=1 (default: none)
#   names   step names, in mark order (default: step1 step2 ...)
#
# Prints per group: calls, then for each step the total cycles, NPU, cache and
# CPU (= cycles - NPU - cache) and the average per call.
/^Cycles:/ { cur++; next }
/^\[STEP\]/ {
  if (cur != (sample == "" ? 1 : sample)) next
  if (tag != "" && $2 != tag) next
  key = "all"
  bar = 0
  for (i = 3; i <= NF; i++) {
    if ($i == "|") { bar = i; break }
    if (group != "" && index($i, group "=") == 1) key = $i
  }
  if (!bar) next
  if (!(key in calls)) order[++ng] = key
  calls[key]++
  for (i = bar + 1; i <= NF; i++) {
    s = i - bar
    split($i, v, "/")
    C[key, s] += v[1]; N[key, s] += v[2]; K[key, s] += v[3]
    if (s > nsteps) nsteps = s
  }
}
END {
  if (!ng) { print "no [STEP] lines for this tag / sample"; exit 1 }
  ns = split(names, nm, " ")
  for (g = 1; g <= ng; g++) {
    key = order[g]; n = calls[key]
    printf "%s %s: %d calls\n", (tag == "" ? "all" : tag), key, n
    printf "  %-12s %10s %10s %9s %9s | %9s %9s\n", "step", "cycles", "npu", "cache", "cpu", "cyc/call", "cpu/call"
    tc = tn = tk = 0
    for (s = 1; s <= nsteps; s++) {
      name = (s <= ns) ? nm[s] : "step" s
      c = C[key, s]; np = N[key, s]; k = K[key, s]; cpu = c - np - k
      tc += c; tn += np; tk += k
      printf "  %-12s %10d %10d %9d %9d | %9d %9d\n", name, c, np, k, cpu, c / n, cpu / n
    }
    printf "  %-12s %10d %10d %9d %9d | %9d %9d\n", "TOTAL", tc, tn, tk, tc - tn - tk, tc / n, (tc - tn - tk) / n
  }
}

#!/bin/bash
# run.sh split over several xsim processes: the same RTL, testbench and cases,
# with and without random AXI stalls (STALL 1 and 0).
#
#   usage: tools/hw_sim/run_parallel.sh [jobs]      (default 9; 0.25 GB each)
#   env:   STALLS   which settings (default "0 1")
#          OUT      work and log directory (default tools/hw_sim/build_par)
#          RANGES   only these cases, e.g. "23-37 112-126" (default: all)
#
# A case may use what an earlier case left in the NPU's buffers (X_KEEP,
# BIAS_KEEP, ...), so a chunk must hold the case that wrote it: "deps" below
# finds that from the registers, and the Verilator bench (vl/run.sh) must pass
# the chunk too. A wrong cut can only make a case fail, never pass: buffers
# nobody wrote are X here. (Verilator alone is not enough: it has no X, and a
# case whose output is all clamped passes with any input.) Each chunk starts
# with case PRE (default 11, a packed GEMM with N = 48; see tb_npu.v). A chunk
# with a packed GEMM of odd N and K > 512 starts with case 12 instead (K = 2048,
# fills every W bank): case 11 leaves W words above K = 512 unwritten. Ends with
# PARALLEL_PASS or PARALLEL_FAIL. All 271 cases, both settings: hours, not
# minutes (10 cores).
set -e
J=${1:-9}
HERE=$(cd "$(dirname "$0")" && pwd)
R=$HERE/../..
OUT=${OUT:-$HERE/build_par}
[ -n "${XILINX_VIVADO:-}" ] || source "${VIVADO_SETTINGS:-$HOME/Xilinx/Vivado/2024.1/settings64.sh}" > /dev/null
"$HERE/vl/run.sh" 0 0 > /dev/null
rm -rf "$OUT"; mkdir -p "$OUT/log"; cd "$OUT"
g++ -O2 -std=c++17 -I "$R/Platform/build/sw/src/third_party/gemmlowp" -o gen_tests "$HERE/gen_tests.cc"
./gen_tests > gen.log
N=$(cat ncases.txt)
S=$R/Platform/hw/srcs
xvlog -nolog "$HERE/tb_npu.v" "$S/NPU.v" "$S"/npu_*.v "$XILINX_VIVADO/data/verilog/src/glbl.v" > xvlog.log
for s in ${STALLS:-0 1}; do
  xelab -nolog -O3 -L unisims_ver -generic_top "STALL=$s" -generic_top "NCASES=$N" tb_npu glbl -s "snap$s" > "xelab$s.log" &
done
wait
# every case on its own: "<case> <cycles> <1 = passes alone>"
if [ ! -s "$HERE/vl/build/single.txt" ] || [ "$HERE/vl/build/single.txt" -ot "$HERE/vl/build/obj/tb" ]; then
  (cd "$HERE/vl/build"; seq 0 $((N - 1)) | STALL=1 xargs -P "$J" -I{} sh -c './obj/tb {} {} 2>&1 | grep "^case"' \
     | sed 's/^case \([0-9]*\) .* cycles=\([0-9]*\) .*bad=\([0-9]*\).*/\1 \2 \3/' | awk '{print $1, $2, $3 == 0}' | sort -n > single.txt)
fi
# deps.txt: "<case> <earliest case whose buffer contents it uses>"
python3 - > deps.txt <<'P'
v = [int(l, 16) for l in open('cfg.hex').read().split()]
wr = {}  # buffer -> case that wrote it last (X bank region A / B, bias banks)
for c in range(len(v) // 35):
    r = v[c * 35:c * 35 + 35]
    op, f, rd, w = r[34], r[7], [], []
    if op == 1:
        keep, b = f & 4, (f & 4) and (f & 8)
        if keep: rd.append('B' if b else 'A')
        else: w.append('A')
        if f & 0x2000: rd.append('B')            # REF: the row kept with region B
        if (f & 16) and b: w.append('A')         # Y_XBANK
        if (f & 128) and not b: w.append('B')    # Y_XBANK_B
        if f & 0x1000: rd.append('bias')         # BIAS_KEEP
        if f & 0x800: w.append('bias')           # ACC_BIAS
    elif op == 2:
        if f & 12: rd.append('B')
        if f & 64: w.append('B')
    print(c, min([wr[x] for x in rd] + [c]))
    for x in w: wr[x] = c
P
# the chunks (stdin: "<cycles> <first> <last>") that need a case before <first>
badcut() { awk 'NR == FNR { d[$1] = $2; next } { for (i = $2; i <= $3; ++i) if (d[i] < $2) { print $2; next } }' deps.txt -; }
# chunks of up to 120 K cycles; a wrong cut is joined with the chunk before it
if [ -n "${RANGES:-}" ]; then
  for r in $RANGES; do awk -v a="${r%-*}" -v b="${r#*-}" '$1 >= a && $1 <= b {c += $2} END {print c, a, b}' "$HERE/vl/build/single.txt"; done > chunks.txt
  [ -z "$(badcut < chunks.txt)" ] || { echo "RANGES: these start too late (see deps.txt):" $(badcut < chunks.txt); exit 1; }
else
  awk 'function out() { if (n) print c, a, b } $3 && c + $2 > 120000 { out(); n = 0; c = 0 }
       { if (!n) a = $1; n = 1; b = $1; c += $2 } END { out() }' "$HERE/vl/build/single.txt" > cuts.txt
  while :; do
    (cd "$HERE/vl/build"; awk '{print $2, $3}' "$OUT/cuts.txt" | xargs -P "$J" -L 1 sh -c './obj/tb $0 $1 > /dev/null 2>&1 || echo $0') > badcuts.txt
    badcut < cuts.txt >> badcuts.txt
    [ -s badcuts.txt ] || break
    sort -k2n cuts.txt | awk 'NR == FNR { bad[$1]; next } ($2 in bad) && n { c += $1; b = $3; next }
         { if (n) print c, a, b; n = 1; c = $1; a = $2; b = $3 } END { print c, a, b }' badcuts.txt - > cuts2.txt
    mv cuts2.txt cuts.txt
  done
  mv cuts.txt chunks.txt
fi
# chunks.txt gets a 4th column: the warm-up case
python3 - "${PRE:-11}" <<'P'
import sys
v = [int(l, 16) for l in open('cfg.hex').read().split()]
def cold(c):  # packed GEMM (no W offset, W not transposed), odd N, K > 512
    r = v[c * 35:c * 35 + 35]
    return r[34] == 1 and r[12] == 0 and not r[30] & 2 and r[10] % 2 and r[9] > 512
L = [l.split() for l in open('chunks.txt')]
with open('chunks.txt', 'w') as f:
    for n, a, b in L:
        print(n, a, b, 12 if any(cold(c) for c in range(int(a), int(b) + 1)) else sys.argv[1], file=f)
P
for s in ${STALLS:-0 1}; do awk -v s="$s" '{print $1, s, $2, $3, $4}' chunks.txt; done | sort -rn > queue.txt
cat > job.sh <<'J'
#!/bin/bash
# job.sh <cycles> <stall> <first> <last> <warm-up case>
D=w_$2_$3; mkdir -p $D/xsim.dir; cd $D
cp -r ../xsim.dir/snap$2 xsim.dir/; for f in work xsim.svtype; do ln -sfn ../../xsim.dir/$f xsim.dir/$f; done
ln -sf ../mem32.hex ../exp32.hex ../cfg.hex .
xsim -nolog snap$2 -testplusarg FIRST=$3 -testplusarg LAST=$4 -testplusarg PRE=$5 -R > ../log/s$2_$3_$4.log 2>&1
cd ..; rm -rf $D
J
xargs -P "$J" -L 1 bash job.sh < queue.txt
bad=0
for s in ${STALLS:-0 1}; do
  ok=$(cat log/s${s}_*.log | grep "^case .* mismatches=0 " | cut -d: -f1 | sort -u | wc -l)
  p=$(grep -l "ALL TESTS PASSED" log/s${s}_*.log | wc -l); t=$(wc -l < chunks.txt)
  e=$(cat log/s${s}_*.log | grep -cE "ERROR|FAILED|TIMEOUT|REGW return|STATUS" || true)
  [ -z "${RANGES:-}" ] || N=$( (awk '{for (i = $2; i <= $3; ++i) print i; print $4}' chunks.txt) | sort -u | wc -l)
  echo "STALL=$s: $ok/$N cases without mismatch, $p/$t chunks passed, $e error lines"
  [ "$ok" = "$N" ] && [ "$p" = "$t" ] && [ "$e" = 0 ] || bad=1
done
[ $bad = 0 ] && echo PARALLEL_PASS || { echo PARALLEL_FAIL; exit 1; }

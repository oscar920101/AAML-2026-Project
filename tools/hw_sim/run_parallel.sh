#!/bin/bash
# run.sh split over several xsim processes: the same RTL, testbench and cases,
# with and without random AXI stalls (STALL 1 and 0).
#
#   usage: tools/hw_sim/run_parallel.sh [jobs]      (default 9; 0.25 GB each)
#   env:   STALLS   which settings (default "0 1")
#          OUT      work and log directory (default tools/hw_sim/build_par)
#
# A case may use what the case before it left in the NPU's buffers, so the list
# is cut only in front of cases that pass on their own in the Verilator bench
# (vl/run.sh, run first). A wrong cut can only make a case fail, never pass:
# buffers nobody wrote are X here. Ends with PARALLEL_PASS or PARALLEL_FAIL.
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
# chunks of up to 120 K cycles, longest first
awk 'function out() { if (n) print c, a, b } $3 && c + $2 > 120000 { out(); n = 0; c = 0 }
     { if (!n) a = $1; n = 1; b = $1; c += $2 } END { out() }' "$HERE/vl/build/single.txt" > chunks.txt
for s in ${STALLS:-0 1}; do awk -v s="$s" '{print $1, s, $2, $3}' chunks.txt; done | sort -rn > queue.txt
cat > job.sh <<'J'
#!/bin/bash
# job.sh <cycles> <stall> <first> <last>
D=w_$2_$3; mkdir -p $D/xsim.dir; cd $D
cp -r ../xsim.dir/snap$2 xsim.dir/; for f in work xsim.svtype; do ln -sfn ../../xsim.dir/$f xsim.dir/$f; done
ln -sf ../mem32.hex ../exp32.hex ../cfg.hex .
xsim -nolog snap$2 -testplusarg FIRST=$3 -testplusarg LAST=$4 -R > ../log/s$2_$3_$4.log 2>&1
cd ..; rm -rf $D
J
xargs -P "$J" -L 1 bash job.sh < queue.txt
bad=0
for s in ${STALLS:-0 1}; do
  ok=$(cat log/s${s}_*.log | grep -c "^case .* mismatches=0 ")
  p=$(grep -l "ALL TESTS PASSED" log/s${s}_*.log | wc -l); t=$(wc -l < chunks.txt)
  e=$(cat log/s${s}_*.log | grep -cE "ERROR|FAILED|TIMEOUT|REGW return|STATUS" || true)
  echo "STALL=$s: $ok/$N cases without mismatch, $p/$t chunks passed, $e error lines"
  [ "$ok" = "$N" ] && [ "$p" = "$t" ] && [ "$e" = 0 ] || bad=1
done
[ $bad = 0 ] && echo PARALLEL_PASS || { echo PARALLEL_FAIL; exit 1; }

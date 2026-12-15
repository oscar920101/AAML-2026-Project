#!/usr/bin/env python3
"""Program the FPGA once, then do several `make run`s in a row.

For each binary this does what `make run` (Platform/sw/upload.py) does:
open the UART (the DTR line resets the SoC), wait for the boot ROM's "SYNC",
upload the image over JTAG-AXI, send 'D'. Then it types 't' and logs until
the "Total for 5 samples" time.

Why: the TAs may program once and run several times. The D-cache's valid
and dirty bits have no reset in the course code, so lines of the previous
program used to survive the UART reset and overwrite the new image (fixed
by the D-cache INIT walk in dcache_pro.v, see NOTES.md round 28). Called by
rerun_test.sh.

usage: rerun_runs.py [--port /dev/ttyUSB1] <bit> <log_prefix> <a.bin> [<b.bin> ...]
Logs: <log_prefix>_run<k>.log, one per binary.
"""
import argparse
import os
import sys
import time

import serial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_board as rb  # noqa: E402  (JTAG server, programming, upload)

SYNC_TIMEOUT_S = 60
RUN_TIMEOUT_S = 900
GAP_BETWEEN_RUNS_S = 3     # each `make run` is a new process, seconds apart


def wait_for_sync(ser, k):
    buf, t0 = "", time.time()
    while "SYNC" not in buf:
        buf += ser.read(4096).decode("utf-8", "replace")
        if time.time() - t0 > SYNC_TIMEOUT_S:
            sys.exit("run %d: no SYNC after opening the UART; got %r" % (k, buf[-300:]))


def run_once(port, k, bin_path, log_path):
    ser = serial.Serial(port, 115200, timeout=0.1)   # opening it = DTR reset
    if True:
        # Under WSL (usbipd) opening the port does not always give the DTR
        # edge; force one, as a fresh port open on a native Linux PC does.
        # Also for run 0: the SYNC printed after programming is gone by the
        # time the port is opened, so a missing edge left run 0 waiting.
        ser.dtr = False
        time.sleep(0.5)
        ser.dtr = True
    wait_for_sync(ser, k)
    rb.upload(bin_path)
    ser.write(b"D")
    ser.flush()
    text, sent, t0 = "", False, time.time()
    with open(log_path, "w") as logf:
        while time.time() - t0 < RUN_TIMEOUT_S:
            chunk = ser.read(4096).decode("utf-8", "replace")
            if chunk:
                logf.write(chunk)
                logf.flush()
                text += chunk
            if not sent and text.rstrip().endswith("main>"):
                time.sleep(0.2)
                ser.write(b"t")
                sent = True
            if "Total for" in text and "ms" in text.split("Total for")[-1]:
                time.sleep(2)
                logf.write(ser.read(4096).decode("utf-8", "replace"))
                break
    ser.close()


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("bit")
    ap.add_argument("log_prefix")
    ap.add_argument("bins", nargs="+")
    args = ap.parse_args()

    rb.start_server()
    rb.reprogram(args.bit)            # the one `make prog`
    time.sleep(5)
    for k, bin_path in enumerate(args.bins):
        if k:
            time.sleep(GAP_BETWEEN_RUNS_S)
        log_path = "%s_run%d.log" % (args.log_prefix, k)
        run_once(args.port, k, bin_path, log_path)
        print("run %d (%s) done -> %s" % (k, bin_path, log_path))


if __name__ == "__main__":
    main()

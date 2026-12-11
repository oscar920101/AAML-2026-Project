#!/usr/bin/env python3
"""Unattended board run (no button press needed).

  1. starts the Vivado JTAG-to-AXI server (port 3122) if not running
  2. opens the UART
  3. resets the SoC by re-programming the FPGA through that server
     (equivalent to pressing the CPU reset button)
  4. waits for the BIOS "SYNC", uploads main.bin through JTAG-to-AXI,
     sends 'D' (jump to app)
  5. types menu keys (default: "t") and logs everything until a stop pattern
  6. leaves the app through its warm-reboot item (lab menu 'r'), so that the
     next run may skip step 3 and upload only the chunks that changed

Warm runs: opening the UART resets the SoC (DTR). The D-cache valid and
dirty bits are distributed RAM; before the D-cache INIT walk (NOTES.md
round 28) they had no reset, and lines of the previous run survived into the
next one. The warm-reboot item still writes back and evicts the D-cache
first, and a warm run is only made when step 6 of the previous run
succeeded. For the grader's flow (program once, `make run` several times)
use rerun_test.sh.

usage: run_board.py --bin main.bin --bit out.bit [--keys t] [--log out.log]
                    [--until "Total for"] [--timeout 3600]
"""
import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time

import serial

DDR_BASE = 0x60000000
PORT = 3122
WORDS_PER_TXN = 256
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SERVER_TCL = os.path.join(ROOT, "Platform", "hw", "jtag_server.tcl")


def log(msg):
    print(f">> [run_board] {msg}", flush=True)


def server_alive():
    try:
        with socket.create_connection(("localhost", PORT), timeout=0.2):
            return True
    except OSError:
        return False


def start_server():
    if server_alive():
        return
    log("starting Vivado JTAG server ...")
    logf = open("/tmp/run_board_jtag_server.log", "w")
    subprocess.Popen(["vivado", "-mode", "tcl", "-source", SERVER_TCL,
                      "-notrace", "-nolog", "-nojournal"],
                     stdin=subprocess.DEVNULL, stdout=logf,
                     stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while not server_alive():
        if time.time() - t0 > 120:
            sys.exit("JTAG server did not come up (see /tmp/run_board_jtag_server.log)")
        time.sleep(0.5)
    log("JTAG server ready")


def tcl(cmd, timeout=600, progress=False):
    """Send one Tcl line to the server; return list of extra lines before DONE."""
    with socket.create_connection(("localhost", PORT), timeout=timeout) as s:
        s.sendall((cmd + "\r\n").encode())
        f = s.makefile("r")
        out = []
        for line in f:
            line = line.strip()
            if line == "DONE":
                return out
            if line.startswith("ERROR"):
                raise RuntimeError(f"Tcl error for '{cmd[:80]}': {line}")
            if progress and line.startswith("PROGRESS"):
                _, a, b = line.split()
                pct = int(a) * 100 // int(b)
                sys.stdout.write(f"\r   upload {pct:3d}%")
                sys.stdout.flush()
            else:
                out.append(line)
        raise RuntimeError("server closed connection")


def reprogram(bit):
    log(f"reprogramming FPGA (reset) with {bit}")
    tcl("set ::dev [current_hw_device]; "
        f"set_property PROGRAM.FILE {{{bit}}} $::dev; "
        "program_hw_devices $::dev; refresh_hw_device $::dev; "
        "set ::hw_axi [lindex [get_hw_axis] 0]; reset_hw_axi $::hw_axi")


LAST_IMG = "/tmp/run_board_last_image.bin"
MODEL_OFF = 0x400000   # .model section offset (see runtime/linker.ld)


def upload(bin_path, prev=None, always_from=None):
    """Upload image; if prev (bytes now in DDR) is given, skip identical chunks
    below always_from (the writable sections after the model are always sent)."""
    data = open(bin_path, "rb").read()
    txn = WORDS_PER_TXN * 4
    data += b"\x00" * ((-len(data)) % txn)
    offs = []
    for off in range(0, len(data), txn):
        if (prev is not None and off + txn <= len(prev)
                and (always_from is None or off + txn <= always_from)
                and prev[off:off + txn] == data[off:off + txn]):
            continue
        offs.append(off)
    log(f"uploading {len(offs)} of {len(data) // txn} chunks")
    fd, path = tempfile.mkstemp(suffix=".tcl")
    with os.fdopen(fd, "w") as f:
        for i, off in enumerate(offs):
            chunk = data[off:off + txn]
            words = [int.from_bytes(chunk[j:j + 4], "little") for j in range(0, txn, 4)]
            ds = "_".join(f"{w:08X}" for w in reversed(words))
            f.write(f"create_hw_axi_txn -force t{i} $::hw_axi -type WRITE "
                    f"-address {DDR_BASE + off:08X} -len {WORDS_PER_TXN} -data {{{ds}}}\n"
                    f"run_hw_axi -quiet [get_hw_axi_txns t{i}]\n"
                    f"delete_hw_axi_txn [get_hw_axi_txns t{i}]\n")
            if i % 64 == 63 or i == len(offs) - 1:
                f.write(f'puts $::client_sock "PROGRESS {i + 1} {len(offs)}"\n'
                        "flush $::client_sock\n")
    t0 = time.time()
    try:
        if offs:
            tcl(f"source {path}", timeout=3600, progress=True)
    finally:
        os.unlink(path)
    print()
    log(f"upload took {time.time() - t0:.1f}s")
    with open(LAST_IMG, "wb") as f:
        f.write(data)


PARKED = "/tmp/run_board_parked"   # last run left through warm reboot


def park_in_rom(ser):
    """Lab menu 'r' (from the main or the lab menu): write back and evict the
    D-cache, then jump to the boot ROM, which prints SYNC."""
    for k in (b"\r", b"l", b"r"):
        ser.write(k)
        time.sleep(0.3)
    buf = ""
    t0 = time.time()
    while time.time() - t0 < 5:
        buf += ser.read(4096).decode("utf-8", "replace")
        if "SYNC" in buf.partition("WARM_REBOOT")[2]:
            return True
    return False


def try_warm_reset(ser):
    """The port was just opened (DTR reset): the boot ROM prints SYNC."""
    buf = ""
    t0 = time.time()
    while time.time() - t0 < 5:
        buf += ser.read(4096).decode("utf-8", "replace")
        if "SYNC" in buf:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bit", required=True)
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--keys", default="t")
    ap.add_argument("--log", default=None)
    ap.add_argument("--until", default="Total for")
    ap.add_argument("--after-until", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--cold", action="store_true",
                    help="always reprogram the FPGA and upload everything")
    ap.add_argument("--model-size", type=int, default=42311176)
    a = ap.parse_args()

    start_server()
    parked = os.path.exists(PARKED)
    if parked:
        os.unlink(PARKED)
    ser = serial.Serial(a.port, 115200, timeout=0.1)
    warm = False
    if not a.cold and parked and os.path.exists(LAST_IMG):
        warm = try_warm_reset(ser)
        log("warm reset " + ("OK" if warm else "failed -> cold"))
    if not warm:
        ser.reset_input_buffer()
        reprogram(os.path.abspath(a.bit))
        buf = ""
        t0 = time.time()
        while "SYNC" not in buf:
            buf += ser.read(4096).decode("utf-8", "replace")
            if time.time() - t0 > 60:
                sys.exit(f"no SYNC from BIOS; got: {buf[-500:]!r}")
    log("BIOS SYNC received")
    if warm:
        prev = open(LAST_IMG, "rb").read()
        always_from = MODEL_OFF + (a.model_size & ~1023)
        upload(os.path.abspath(a.bin), prev=prev, always_from=always_from)
    else:
        upload(os.path.abspath(a.bin))
    ser.write(b"D")
    ser.flush()
    log("jump to app")

    logf = open(a.log, "w") if a.log else None
    text = ""
    keys = list(a.keys)
    t0 = time.time()
    done_at = None
    while True:
        chunk = ser.read(4096).decode("utf-8", "replace")
        if chunk:
            sys.stdout.write(chunk)
            sys.stdout.flush()
            if logf:
                logf.write(chunk)
                logf.flush()
            text += chunk
        if keys and text.rstrip().endswith(">"):
            k = keys.pop(0)
            time.sleep(0.2)
            ser.write(k.encode())
            text += f"[key {k}]"
        if done_at is None and a.until and a.until in text:
            done_at = time.time()
        if done_at is not None and time.time() - done_at > a.after_until:
            break
        if time.time() - t0 > a.timeout:
            log("timeout")
            break
    if done_at is not None and park_in_rom(ser):
        open(PARKED, "w").close()
        log("parked in boot ROM (D-cache written back); next run may be warm")
    else:
        log("not parked; next run will be cold")
    ser.close()
    log(f"finished after {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

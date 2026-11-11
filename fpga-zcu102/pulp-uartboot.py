#!/usr/bin/python3
"""Load an ELF into PULP through its UART boot ROM, start it, and show its UART output.

    pulp-uartboot.py app.elf                    # auto-detect the port, load, run, print output
    pulp-uartboot.py app.elf -p /dev/ttyUSB2 --until 'Test success' --timeout 120 --log run.log
    pulp-uartboot.py --ping                     # just find the board and check the boot ROM

Uses the system Python (/usr/bin/python3) because it has pyserial. See loader.c for the protocol.
After a program has run, press CPU_RESET on the ZCU102 to get back to the boot ROM.
"""
import argparse
import os
import re
import struct
import sys
import time
import zlib

import serial
from serial.tools import list_ports

REQ_SYNC, RSP_SYNC = 0xA5, 0x5A
PT_LOAD = 1
CHUNK = 1024
RETRIES = 3
FRAME_TIMEOUT_S = 3.5   # > the loader's mid-frame RX timeout, so a garbled frame always resyncs


class LoaderError(RuntimeError):
    pass


def parse_elf(path):
    """Return (entry, [(load_address, bytes)]) for PT_LOAD segments with file content.

    Segments are loaded at their physical address (LMA), exactly like gdb's `load`.
    """
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF" or data[4] != 1 or data[5] != 1:
        raise LoaderError(f"{path}: not a 32-bit little-endian ELF")
    entry, phoff = struct.unpack_from("<II", data, 24)
    phentsize, phnum = struct.unpack_from("<HH", data, 42)
    segments = []
    for i in range(phnum):
        p_type, p_offset, _vaddr, p_paddr, p_filesz, *_ = struct.unpack_from("<8I", data, phoff + i * phentsize)
        if p_type == PT_LOAD and p_filesz:
            segments.append((p_paddr, data[p_offset:p_offset + p_filesz]))
    return entry, segments


class BootRom:
    def __init__(self, ser, verbose=False):
        self.ser = ser
        self.verbose = verbose

    def _send(self, cmd, payload=b""):
        self.ser.write(bytes([REQ_SYNC, ord(cmd)]) + payload)
        self.ser.flush()

    def _read(self, n, deadline):
        buf = b""
        while len(buf) < n:
            if time.monotonic() > deadline:
                raise LoaderError("timeout waiting for the boot ROM")
            buf += self.ser.read(n - len(buf))
        return buf

    def _response(self, timeout):
        """Skip text (banner, trap reports) until a response frame; return its status char."""
        deadline = time.monotonic() + timeout
        text = b""
        while True:
            b = self._read(1, deadline)[0]
            if b == RSP_SYNC:
                if text.strip() and self.verbose:
                    print(f"[rom] {text.decode(errors='replace').strip()}")
                if b"TRAP" in text:
                    raise LoaderError(f"boot ROM trapped: {text.decode(errors='replace').strip()}")
                return chr(self._read(1, deadline)[0])
            text += bytes([b])
            if b"TRAP" in text and text.endswith(b"\n"):
                raise LoaderError(f"boot ROM trapped: {text.decode(errors='replace').strip()}")

    def ping(self, timeout=FRAME_TIMEOUT_S):
        self.ser.reset_input_buffer()
        self._send("P")
        status = self._response(timeout)
        if status != "P":
            raise LoaderError(f"unexpected ping status {status!r}")
        version, ram_lo, ram_hi = struct.unpack("<III", self._read(12, time.monotonic() + timeout))
        return version, ram_lo, ram_hi

    def load_chunk(self, addr, data):
        crc = zlib.crc32(data) & 0xFFFFFFFF
        self._send("L", struct.pack("<II", addr, len(data)) + data + struct.pack("<I", crc))
        status = self._response(FRAME_TIMEOUT_S + len(data) * 10 / self.ser.baudrate)
        if status == "K":
            return
        if status == "E":
            seen, = struct.unpack("<I", self._read(4, time.monotonic() + FRAME_TIMEOUT_S))
            raise LoaderError(f"CRC mismatch at 0x{addr:08x}: sent 0x{crc:08x}, PULP saw 0x{seen:08x}")
        if status == "R":
            raise LoaderError(f"boot ROM refused 0x{addr:08x}+{len(data)} (overlaps its RAM)")
        raise LoaderError(f"load status {status!r} at 0x{addr:08x}")

    def crc(self, addr, length):
        self._send("C", struct.pack("<II", addr, length))
        status = self._response(FRAME_TIMEOUT_S + length * 1e-5)  # ~60 FC cycles/byte at 10 MHz
        if status != "C":
            raise LoaderError(f"crc status {status!r}")
        return struct.unpack("<I", self._read(4, time.monotonic() + FRAME_TIMEOUT_S))[0]

    def jump(self, entry):
        self._send("J", struct.pack("<I", entry))
        status = self._response(FRAME_TIMEOUT_S)
        if status != "J":
            raise LoaderError(f"jump status {status!r}")


CP210X_VID = 0x10C4  # the ZCU102's CP2108 quad USB-UART


def candidate_ports():
    """CP210x serial ports only: never write to the FTDI of the onboard JTAG (J2), whose
    serial-mode TXD/RXD pins are the JTAG TCK/TDI lines."""
    return sorted(p.device for p in list_ports.comports() if p.vid == CP210X_VID)


def find_port(baud):
    """Ping every CP2108 port at once; return the one where the boot ROM answers."""
    ports = []
    for dev in candidate_ports():
        try:
            s = serial.Serial(dev, baud, timeout=0.05)
            s.reset_input_buffer()
            s.write(bytes([REQ_SYNC, ord("P")]))
            ports.append((dev, s))
        except serial.SerialException as e:
            print(f"  {dev}: {e}")
    found = None
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline and not found:
        for dev, s in ports:
            data = s.read(64)
            i = data.find(bytes([RSP_SYNC, ord("P")]))
            if i >= 0:
                found = dev
                break
    for _, s in ports:
        s.close()
    return found


def wait_for_rom(rom, total_timeout):
    deadline = time.monotonic() + total_timeout
    hinted = False
    while True:
        try:
            return rom.ping()
        except LoaderError:
            if time.monotonic() > deadline:
                raise LoaderError("no answer from the boot ROM: is the bitstream loaded and the port right?")
            if not hinted:
                print("waiting for the boot ROM... (press CPU_RESET on the ZCU102 if a program is running)")
                hinted = True


def load_elf(rom, path, ram, verify=True):
    entry, segments = parse_elf(path)
    ram_lo, ram_hi = ram
    for addr, data in segments:
        if addr < ram_hi and addr + len(data) > ram_lo:
            raise LoaderError(f"segment 0x{addr:08x}+{len(data)} overlaps the boot ROM RAM "
                              f"[0x{ram_lo:08x}, 0x{ram_hi:08x})")
    total = sum(len(d) for _, d in segments)
    t0 = time.monotonic()
    sent = 0
    for addr, data in segments:
        print(f"  segment 0x{addr:08x}  {len(data):7d} bytes")
        for off in range(0, len(data), CHUNK):
            chunk = data[off:off + CHUNK]
            for attempt in range(RETRIES):
                try:
                    rom.load_chunk(addr + off, chunk)
                    break
                except LoaderError as e:
                    if attempt == RETRIES - 1:
                        raise
                    print(f"    retry 0x{addr + off:08x}: {e}")
                    rom.ping()  # resync
            sent += len(chunk)
            print(f"\r  {sent * 100 // total:3d}%  {sent}/{total} bytes", end="", flush=True)
        print()
    # Verify only after everything is loaded: a chunk whose address got garbled on the wire is
    # written to the wrong place (the frame CRC covers only the data), possibly into a segment
    # that was already loaded. Checking every segment at the end catches that too.
    if verify:
        for addr, data in segments:
            want = zlib.crc32(data) & 0xFFFFFFFF
            got = rom.crc(addr, len(data))
            if got != want:
                raise LoaderError(f"verify failed for 0x{addr:08x}: want 0x{want:08x}, got 0x{got:08x}")
    dt = time.monotonic() - t0
    print(f"loaded {total} bytes in {dt:.1f} s ({total / dt / 1024:.1f} KiB/s){', verified' if verify else ''}")
    return entry


def monitor(ser, until=None, timeout=None, log=None):
    """Print the program's UART output until Ctrl-C, a regex match, or a timeout."""
    pattern = re.compile(until) if until else None
    deadline = time.monotonic() + timeout if timeout else None
    text = ""
    try:
        while True:
            data = ser.read(256)
            if data:
                chunk = data.decode(errors="replace")
                sys.stdout.write(chunk)
                sys.stdout.flush()
                if log:
                    log.write(chunk)
                    log.flush()
                text = (text + chunk)[-8192:]
                if pattern and pattern.search(text):
                    print("\n[pulp-uartboot] --until pattern matched")
                    return 0
            if deadline and time.monotonic() > deadline:
                # --until is the success criterion: a timeout is a failure only if it was given
                print(f"\n[pulp-uartboot] timeout{' (--until pattern NOT seen)' if pattern else ''}")
                return 2 if pattern else 0
    except KeyboardInterrupt:
        print()
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("elf", nargs="?", help="program to load (pulp-sdk build with platform=fpga io=uart)")
    ap.add_argument("-p", "--port", default=os.environ.get("PULP_UART") or "auto",
                    help="serial port, or 'auto' (default: $PULP_UART, else auto)")
    ap.add_argument("-b", "--baud", type=int, default=115200, help="must match the boot ROM build")
    ap.add_argument("--ping", action="store_true", help="only check that the boot ROM answers")
    ap.add_argument("--no-verify", action="store_true", help="skip the CRC read-back of each segment")
    ap.add_argument("--no-run", action="store_true", help="load but don't jump")
    ap.add_argument("--until", help="stop monitoring when the output matches this regex")
    ap.add_argument("--timeout", type=float,
                    help="stop monitoring after this many seconds (exit 2 if --until was not matched)")
    ap.add_argument("--log", help="also write the program output to this file")
    ap.add_argument("--wait", type=float, default=60, help="seconds to wait for the boot ROM (default 60)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if not args.elf and not args.ping:
        ap.error("give an ELF to load, or --ping")

    port = args.port
    if port == "auto":
        port = find_port(args.baud)
        if not port:
            sys.exit("boot ROM not found on any /dev/ttyUSB*: bitstream loaded? press CPU_RESET and retry, or pass -p")
        print(f"boot ROM found on {port}")

    with serial.Serial(port, args.baud, timeout=0.05) as ser:
        rom = BootRom(ser, args.verbose)
        try:
            version, ram_lo, ram_hi = wait_for_rom(rom, args.wait)
            print(f"boot ROM v{version >> 16}.{version & 0xFFFF} on {port}, "
                  f"loader RAM [0x{ram_lo:08x}, 0x{ram_hi:08x})")
            if args.ping:
                return 0
            entry = load_elf(rom, args.elf, (ram_lo, ram_hi), verify=not args.no_verify)
            if args.no_run:
                return 0
            print(f"jumping to 0x{entry:08x}\n" + "-" * 60)
            rom.jump(entry)
        except LoaderError as e:
            sys.exit(f"error: {e}")
        log = open(args.log, "w") if args.log else None
        try:
            return monitor(ser, args.until, args.timeout, log)
        finally:
            if log:
                log.close()


if __name__ == "__main__":
    sys.exit(main())

import os
import re
import shlex
import signal
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L2_BASE = 0x1C000000        # pulp-open L2


def l2_buffer_offset(stdout: str) -> int:
    """Bytes of L2 below the activation buffer of a run (main.c prints where pi_l2_malloc placed it)."""
    return int(re.search(r"L2 Buffer alloc initial\s+@ 0x([0-9a-fA-F]+)", stdout).group(1), 16) - L2_BASE


def measure_code_reserve(app_dir: str, num_cores: int, slack: int = 1024, make_args: str = "") -> int:
    """
    The "code reserved space" an L3 app really needs, measured with one GVSoC run instead of guessed: everything
    below its activation buffer (linked code and data, plus what the runtime allocates at start, e.g. the file
    system table, which grows with the layers), plus `slack` for the small change of the code when the tiling
    changes with the new reserve; rounded up to 1 KB. Regenerate with it to tile against the real free L2.
    Measure the build you will run: make_args="DEBUG=1" for the debug one, whose code is larger (generate it first
    with a reserve big enough for its buffer to be allocated at all, e.g. 300000).
    """
    offset = l2_buffer_offset(run_gvsoc(app_dir, num_cores, make_args=make_args))
    return -(-(offset + slack) // 1024) * 1024


# DORY's own L2 data in an L2-only app (headers/, main.c): the constants (Weights_<layer>), the network input, the
# activation buffer. Not Weights_name, network.c's table of pointers to them: that is program data.
DORY_L2_DATA = re.compile(r"^(Weights_(?!name$)\w+|L2_input_h|l2_buffer)$")
_UNITS = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}


def program_size(build_output: str, elf: str) -> tuple:
    """
    (L2 the linker uses, of which DORY's data) for an L2-only build: the linker's L2 usage (-Wl,--print-memory-usage,
    the extent of everything it placed in L2, gaps between the banks included) and the sizes of DORY's arrays in
    the ELF. Their difference is the program: code, stack, runtime data, alignment.
    """
    match = re.search(r"^\s*L2:\s+(\d+) (B|KB|MB|GB)\s", build_output, re.M)
    if match is None:
        raise RuntimeError("no L2 line in the linker's memory usage (-Wl,--print-memory-usage)")
    used = int(match.group(1)) * _UNITS[match.group(2)]
    nm = os.path.join(os.environ.get("PULP_RISCV_GCC_TOOLCHAIN", "/riscv-nn-toolchain"), "bin", "riscv32-unknown-elf-nm")
    symbols = subprocess.run([nm, "-S", elf], capture_output=True, text=True, check=True).stdout
    dory = sum(int(size, 16) for _, size, _, name in (l.split() for l in symbols.splitlines() if len(l.split()) == 4)
               if DORY_L2_DATA.match(name))
    return used, dory


def measure_program_size(app_dir: str, num_cores: int, platform: str = "gvsoc", make_args: str = "",
                         slack: int = 1024) -> int:
    """
    The "program reserved space" of an L2-only app (PULP_L2), measured on a build of it: the L2 the linker gives to
    everything but DORY's data (program_size), plus `slack`, rounded up to 1 KB. Regenerate with it in the config:
    the HW parser's schedulability check then covers the whole L2 (activations + weights + input + program).
    Measure the build you will run: platform="fpga" for the board (its UART driver), make_args="DEBUG=1" for the
    debug build.
    """
    used, dory = l2_footprint(app_dir, num_cores, platform, make_args)
    return -(-(used - dory + slack) // 1024) * 1024


def l2_footprint(app_dir: str, num_cores: int, platform: str = "gvsoc", make_args: str = "") -> tuple:
    """Builds the app (no run) and returns program_size's (L2 the linker uses, of which DORY's data)."""
    out = _make_run(app_dir, num_cores, platform, 600, make_args, targets="clean all")
    debug = "debug/" if "DEBUG=1" in make_args else ""
    return program_size(out, os.path.join(app_dir, "BUILD", "PULP", "GCC_RISCV", debug + "main", "main"))


def run_gvsoc(app_dir: str, num_cores: int, timeout: int = 300, make_args: str = "") -> str:
    """
    Builds and runs a generated app on GVSoC with the Docker image's PULP SDK; returns its output.
    make_args are added to the make command line, e.g. "VCD=1" for the traces of core_utilization.

    The run gets its own process group, killed as a whole on a timeout or an interrupt: killing only the
    shell leaves make and GVSoC spinning forever when the app hangs. Raises TimeoutError on a hang and
    RuntimeError on a build/run error, both with the last output (line-buffered, so it shows where it stopped).
    """
    return _make_run(app_dir, num_cores, "gvsoc", timeout, make_args)


def run_board(app_dir: str, num_cores: int, timeout: int = 900, make_args: str = "") -> str:
    """
    Builds and runs a generated L2-only app (PULP.PULP_L2) on PULP on the ZCU102; returns its output, which has the
    same checksums and PERF_LOG lines as on GVSoC (check_output, statistics). Run it in the Docker image, with
    the FPGA programmed (pulp-zcu102: make program) and PULP in its UART boot ROM: after a completed run the app
    returns there by itself, so consecutive runs, of this app or of others, need no CPU_RESET (with pulp-zcu102's
    bitstream that has the pulp_soc cluster-reset patch, see network.c). After a hang or an app error they do.
    make_args as for run_gvsoc, e.g. "DEBUG=1". The app's own timeout is the Makefile's BOARD_ARGS (600 s).
    """
    out = _make_run(app_dir, num_cores, "fpga", timeout, make_args)
    error = re.search(r"^ERROR:.*$", out, re.M)
    if error:                           # the app stopped itself (stack guard, L2 allocator): PULP stays stopped
        raise RuntimeError(f"board: the app stopped: {error.group(0)} (press CPU_RESET). Last output:\n{out[-3000:]}")
    return out


def _make_run(app_dir: str, num_cores: int, platform: str, timeout: int, make_args: str,
              targets: str = "clean all run") -> str:
    sdk = os.path.join(ROOT, ".devcontainer", "pulp_sdk.sh")
    cmd = (
        f"source {shlex.quote(sdk)}; export PATH=/dory_env/bin:$PATH; "
        f"stdbuf -oL make -C {shlex.quote(app_dir)} {targets} platform={platform} CORE={num_cores} {make_args}"
    )
    name = "GVSoC" if platform == "gvsoc" else "board"
    for attempt in (1, 2):
        proc = subprocess.Popen(
            ["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
        )
        try:
            out, _ = proc.communicate(timeout=timeout)
        except BaseException as e:          # timeout, or the notebook cell interrupted
            os.killpg(proc.pid, signal.SIGKILL)
            out, _ = proc.communicate()
            if isinstance(e, subprocess.TimeoutExpired):
                raise TimeoutError(f"{name}: no result after {timeout} s, the app hangs. Last output:\n{out[-3000:]}") from None
            raise
        # the toolchain's GCC 7.1.1 now and then segfaults in LTO (merge_in_block, or the ltrans of a kernel, e.g.
        # pulp_nn_conv_u4_u4_i4.c), about 1 build in 70 with parallel builds; the same sources build on the next
        # try, so only that error gets one retry. Under heavy load it can fail several times in a row (8 copies of
        # shufflenet_case_2 at once: 3-4 runs of 16, with 2 or 3 tries alike; not the stack): rerun those tests
        if not (proc.returncode and "internal compiler error" in out and attempt == 1):
            break
    if platform == "fpga" and "--until pattern NOT seen" in out:     # pulp-uartboot.py's own timeout
        raise TimeoutError(f"board: no end-of-run marker, the app hangs (press CPU_RESET). Last output:\n{out[-3000:]}")
    if platform == "fpga" and "boot ROM not found" in out:
        raise RuntimeError(f"board: PULP is not in its boot ROM: is the FPGA programmed? press CPU_RESET. "
                           f"Last output:\n{out[-3000:]}")
    if proc.returncode:
        raise RuntimeError(f"{name}: build/run failed (exit {proc.returncode}). Last output:\n{out[-3000:]}")
    return out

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


def run_gvsoc(app_dir: str, num_cores: int, timeout: int = 300, make_args: str = "") -> str:
    """
    Builds and runs a generated app on GVSoC with the devcontainer's PULP SDK; returns its output.
    make_args are added to the make command line, e.g. "VCD=1" for the traces of core_utilization.

    The run gets its own process group, killed as a whole on a timeout or an interrupt: killing only the
    shell leaves make and GVSoC spinning forever when the app hangs. Raises TimeoutError on a hang and
    RuntimeError on a build/run error, both with the last output (line-buffered, so it shows where it stopped).
    """
    sdk = os.path.join(ROOT, ".devcontainer", "pulp_sdk.sh")
    cmd = (
        f"source {shlex.quote(sdk)}; export PATH=/dory_env/bin:$PATH; "
        f"stdbuf -oL make -C {shlex.quote(app_dir)} clean all run platform=gvsoc CORE={num_cores} {make_args}"
    )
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
                raise TimeoutError(f"GVSoC: no result after {timeout} s, the app hangs. Last output:\n{out[-3000:]}") from None
            raise
        # the toolchain's GCC 7.1.1 now and then segfaults in LTO (merge_in_block), about 1 build in 70 with
        # parallel builds; the same sources build on the next try, so only that error gets one retry
        if not (proc.returncode and "internal compiler error" in out and attempt == 1):
            break
    if proc.returncode:
        raise RuntimeError(f"GVSoC: build/run failed (exit {proc.returncode}). Last output:\n{out[-3000:]}")
    return out

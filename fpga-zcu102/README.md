# Building ALADIN / pulp-sdk programs for PULP on the ZCU102 FPGA

This folder is the **software side** of running PULP on the Xilinx ZCU102. It produces ELF files.
The **hardware side** is a separate repo (`pulp-zcu102`). It builds the bitstream, configures the
board, and runs ELFs over the USB-UART with `make run ELF=...`. The two repos meet only at the
**ELF contract** below.

> Status (2026-11-09): moved here from `pulp-zcu102` and parked. The pulp-sdk smoke tests work on
> the board. Running the ALADIN network itself is still to do: see [TODO](#todo-to-tackle-later).

## Contents

| File | What it is |
|---|---|
| `pulp-sdk-0001-fpga-fixed-frequencies.patch` | pulp-sdk fix that is **required** on the FPGA (see below) |
| `build-sdk-test.sh` | builds any pulp-sdk test/app for the FPGA, inside the pulp-sdk Docker image |
| `build/` (git-ignored) | built ELFs and logs: `hello-fpga.elf`, `hello-cluster.elf`, `cluster-fork.elf` |

## Why the SDK patch is needed

The FPGA build of PULP replaces the FLLs with fixed 10 MHz clocks. Their config registers only
return dummy constants, but pulp-sdk (`1f6a59e`) still decodes them as frequencies in
`pos_soc_init()`. The peripheral clock comes out as about 28.6 MHz instead of 10 MHz, so the UART
runs at about 40 kbaud and you get garbage at 115200. `pi_freq_set()`, which DORY mains call, would
overwrite the table too.

The patch makes `pos_soc_init()` use `ARCHI_FPGA_FREQUENCY` on `platform=fpga`, and makes
`pi_freq_set()` a no-op there. Build with `-DARCHI_FPGA_FREQUENCY=10000000` to match the bitstream.

## Usage (smoke tests)

```bash
export PULP_SDK_IMAGE=<the ALADIN devcontainer image>     # docker images | grep -i aladin
./build-sdk-test.sh tests/hello         build/hello-fpga.elf
./build-sdk-test.sh tests/cluster/fork  build/cluster-fork.elf
EXTRA_CFLAGS='-DCLUSTER -DNUM_CORES=8' ./build-sdk-test.sh tests/hello build/hello-cluster.elf

# then, in the hardware repo:
make program
make run ELF=$HOME/projects/ALADIN/fpga-zcu102/build/cluster-fork.elf RUN_ARGS="--until 'Test success' --timeout 60"
```

The script copies `/pulp-sdk` inside the container, applies the patch to the copy, and runs
`make clean build platform=fpga io=uart` with `APP_CFLAGS=-DARCHI_FPGA_FREQUENCY=10000000 $EXTRA_CFLAGS`.
Use `build`, not `all`: `all` also makes a flash image with `gapy`, which isn't needed and fails in
this image (missing `argcomplete`).

Results on the board (2026-11-09):
- `hello-fpga.elf` → `Hello from FC`;
- `cluster-fork.elf` → `Test success`;
- `hello-cluster.elf` → 8 lines, all `core_id: 0` (see TODO 5).

## ELF contract

What the hardware repo needs from an ELF:

1. Built for the `pulp` chip (`pulp-open` / `pulp-open-nn`) with `platform=fpga io=uart` and
   `-DARCHI_FPGA_FREQUENCY=10000000`.
2. Built from a pulp-sdk with `pulp-sdk-0001-fpga-fixed-frequencies.patch` applied.
3. **L2 only:** code and data in `0x1C000000–0x1C07FBFF`. The board has no HyperRAM/HyperFlash (L3).
4. No *loadable* data in `0x1C07FC00–0x1C07FFFF`: that's the boot ROM's working area while loading.
   It's free at runtime.
5. ISA: RV32IMC + XpulpV2. XpulpNN sub-byte instructions are not in this hardware.
6. Recommended: print a final marker line (e.g. `Test success`) so `make run RUN_ARGS="--until ..."`
   can detect the end. Cycle counts come from the perf counters (`pi_perf_*`), which don't depend
   on the 10 MHz clock because all memories are on-chip.

## TODO (to tackle later)

1. **Make the patch permanent:** apply it in `.devcontainer/Dockerfile` right after the pulp-sdk
   checkout (`git checkout 1f6a59e…`), instead of patching a throwaway copy each build.
2. **ALADIN application on FPGA:** build `application/` with
   `make clean build platform=fpga io=uart APP_CFLAGS+=-DARCHI_FPGA_FREQUENCY=10000000`.
   `main.c` calls `pi_freq_set(…, 100000000)`, which the patch turns into a no-op.
3. **L2-only network (blocking):** the current build streams weights from HyperFlash through
   HyperRAM (`CONFIG_HYPERFLASH/HYPERRAM`, readfs, `ram_malloc`), and the board has neither.
   - The weights are about 154 KB, so they fit in L2.
   - Regenerate with a 2-level DORY target (L1+L2). `dory/Hardware_targets/PULP/GAP8_L2` is the
     model to adapt for pulp-sdk.
   - Re-check the L2 budget: 512 KB total, minus code and the boot-ROM window.
4. **Comparable numbers:** run the *same* L2-only build on GVSoC and on the FPGA, and compare the
   per-layer cycle counts.
5. **Cluster printf:** `pi_core_id()` printed from cluster cores shows 0 on every core, although the
   fork test proves the hart IDs are correct. Probably an SDK printf-argument issue on the cluster;
   check it before relying on cluster-side prints.
6. Add an end-of-run marker to the network's output, for `--until`.

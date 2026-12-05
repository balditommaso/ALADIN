ALADIN: Accuracy–Latency–Aware Design-space Inference Analysis for Embedded AI Accelerators
===================================
ALADIN is a HW--SW co-design evaluation tool built on top of the DORY deployment
framework. The tool guides the design-space exploration of quantized neural
networks, from the selection of quantization and implementation strategies
to their evaluation on the target platform.

**Note:** The artifact is anonymized because the associated paper is
currently under review. Parts of the codebase are derived from the
open-source DORY project and therefore retain the corresponding project
structure and references.

How it works
------------

ALADIN takes a quantized network in QONNX format, where every layer carries an `implementation` tag
(e.g. `default`, `lut`, `thresholds`), and evaluates it in four steps:

1. **Implementation-aware model**: per-layer MACs, memory and BOPs of the chosen quantization and
   implementations, independent of the platform.
2. **Code generation**: DORY tiles the network for a PULP cluster (number of cores, L1, L2) and
   generates a C application that uses the pulp-nn-mixed kernels.
3. **Platform-aware model**: a latency estimate of every layer for that platform, from the
   generated tiling; once measurements exist, it is calibrated on them.
4. **Measurement**: the generated application runs on the GVSoC simulator or on PULP on a Xilinx
   ZCU102 FPGA, and every layer is checked bit-exact against an integer reference.

All steps are run by one script, `scripts/experiment.py`, in the project's Docker image, and write CSV
files; `notebooks/plot.ipynb`, on the host, turns them into the figures.

Repository layout
-----------------

| Path | What it is |
|---|---|
| `scripts/experiment.py` | The workflow: steps 1 to 4 for any models and platforms |
| `aladin-docker.sh` | Runs a command (the script, `pytest`, `make`, a shell) in the Docker image, from the host |
| `notebooks/plot.ipynb` | Figures from the CSV files the workflow writes in `output/` |
| `dory/Frontend_frameworks/QONNX/` | ALADIN's frontend: QONNX → DORY graph. `transformations/aladin_trace_model.py` is step 1, `transformations/aladin_latency/` step 3 |
| `dory/Hardware_targets/PULP/` | The PULP targets `PULP_gvsoc` and `PULP_L2`, their tiler, C templates and runtime utilities (`Common/`), and the kernel library (`Backend_Kernels/pulp-nn-mixed`, a git submodule) |
| `dory/Utils/` | `integer_reference.py` (the bit-exact oracle), `gvsoc.py` (build and run an app on GVSoC or on the board), `core_utilization.py` (per-core activity from GVSoC traces) |
| `models/` | The QONNX models (not versioned, see [Models](#models)) |
| `tests/` | The pytest suite (see [Tests](#tests)) |
| `fpga-zcu102/` | Software side of the ZCU102 board: UART loader and run scripts (see [Running on the ZCU102](#running-on-the-zcu102)) |
| `.devcontainer/` | The Docker image (also usable as a VS Code devcontainer): Python environment, PULP SDK and toolchains |
| `application/`, `output/`, `logs/` | Generated: the C application, the CSV results and figures, DORY's intermediate graphs |

Setup
-----

You work on the host; everything that needs the toolchains runs in the project's Docker image, which
has the Python environment (`/dory_env`), the PULP SDK (pinned, with the FPGA patch from
`.devcontainer/`) with its RISC-V toolchain, and GVSoC.

1. Clone with the kernel submodule:
   ```
   git clone --recurse-submodules <repository URL> ALADIN
   ```
   (in an existing clone: `git submodule update --init`).
2. Build the image (once; it takes a while: it downloads the toolchains and builds the PULP SDK):
   ```
   docker build -t aladin-dev .devcontainer
   ```
3. Put the models in `models/` (next section).

Then `./aladin-docker.sh <command>` runs any command in the image, on this repository (mounted at
`/workspaces/ALADIN`), with the Python environment and the PULP SDK set up, and the ZCU102's
USB-UARTs passed in if they are plugged in; the files it writes are yours. Without a command it opens
a shell. `ALADIN_IMAGE` selects another image. The image still works as a VS Code devcontainer
(**Dev Containers: Reopen in Container**), but nothing needs it.

Commands
--------

All from the repository root, on the host. Details in the sections below.

**Image**

| Command | What it does |
|---|---|
| `docker build -t aladin-dev .devcontainer` | Builds the image (once, or after changing `.devcontainer/`) |
| `./aladin-docker.sh` | Opens a shell in the image, on this repository |
| `./aladin-docker.sh <command>` | Runs one command in the image (all the commands below that start with it) |

**Experiments** ([The workflow](#the-workflow-scriptsexperimentpy))

| Command | What it does |
|---|---|
| `./aladin-docker.sh python scripts/experiment.py --model "<name>" [--platform 1 2 3]` | Steps 1 to 4 for those models and platforms, on GVSoC; CSV files in `output/` |
| `... --model all` | Every model in `models/` |
| `... --run-on board` / `--run-on none` | Step 4 on the ZCU102 / no step 4 (steps 1 to 3 only) |
| `... --hardware PULP_gvsoc` | The L3 target instead of the L2-only one |
| `... --debug`, `--verbose Check_all+Perf_final`, `--no-fit-reserve`, `--models-dir DIR`, `--output DIR` | Debug build; also check every layer bit-exact; skip the L2 measurement; other folders |
| `./aladin-docker.sh python scripts/experiment.py --help` | All the options |
| `jupyter notebook notebooks/plot.ipynb` | The figures, on the host (a kernel with pandas, NumPy, Matplotlib); PDFs in `output/images/` |

**A generated application** (`application/`, [Running a generated application](#running-a-generated-application))

| Command | What it does |
|---|---|
| `./aladin-docker.sh make -C application clean all run platform=gvsoc` | Builds and runs it on GVSoC |
| `... platform=gvsoc VCD=1` | The same with GVSoC traces (for `core_utilization`) |
| `... platform=fpga` | Builds and runs it on the ZCU102 (PULP_L2 applications) |
| `... DEBUG=1` | The debug build, in `BUILD/PULP/GCC_RISCV/debug/` ([Debug builds](#debug-builds)) |
| `./aladin-docker.sh make -C application run platform=fpga DEBUG=1 BOARD_ARGS=--no-run` | Loads it on the board without starting it, for the debugger |
| `./aladin-docker.sh python -m dory.Utils.core_utilization app8 app4 app2 --cores 8 4 2 --plot cores.png` | How busy each core is, from the traces of `VCD=1` runs |

**Board** ([Running on the ZCU102](#running-on-the-zcu102); in `~/projects/pulp-zcu102` unless noted)

| Command | What it does |
|---|---|
| `make program` | Programs the FPGA with PULP (once per power-on; also resets PULP) |
| `make ping` | Checks that PULP's boot ROM answers on the UART |
| `make debug` | Starts OpenOCD on the J2 USB-JTAG (gdb on port 3333) |
| `fpga-zcu102/run-zcu102.sh app.elf [--until REGEX] [--timeout S] [--log FILE] [--no-run] [-p PORT]` | Loads and runs an ELF over the UART (what `make run platform=fpga` calls, with `BOARD_ARGS`; in ALADIN, through `aladin-docker.sh`) |
| VS Code task **zcu102: serial monitor** | The application's output (`/dev/ttyUSB2`; another number if the USB ports re-enumerated) |
| VS Code **F5** → "ZCU102: debug app" | Builds the debug build, starts OpenOCD, loads over JTAG, stops at `main()` |
| VS Code **F5** → "ZCU102: attach to loaded app (no load)" | Debugs an application loaded with `BOARD_ARGS=--no-run` |
| `PULP_SDK_IMAGE=aladin-dev fpga-zcu102/build-sdk-test.sh tests/hello build/hello-fpga.elf` | Builds a pulp-sdk test for the board (`fpga-zcu102/README.md`) |

**Tests** ([Tests](#tests))

| Command | What it does |
|---|---|
| `./aladin-docker.sh pytest -n 8` | Everything (GVSoC included), on 8 workers |
| `./aladin-docker.sh pytest -m "not gvsoc"` | Code generation and the integer reference only (fast) |
| `./aladin-docker.sh pytest -k "<expression>"` | A subset, e.g. `-k "resnet and p0"` or `-k views` |
| `./aladin-docker.sh pytest tests --board -m board` | The board tests, on the ZCU102 (not with `-n`) |

**Models** (in the `model_zoo` repository)

| Command | What it does |
|---|---|
| `python export_aladin.py [--out DIR]` | Exports the quantized models as ALADIN-ready QONNX files (default `aladin_models/`); copy them into `models/` |
| `python export_toy.py --out DIR` | Exports the toy models; copy them into `models/toy/` |

Models
------

`models/` is not versioned. The models come from the `model_zoo` repository, whose
`export_aladin.py` exports every quantized model as an ALADIN-ready QONNX file (implementation tags
applied, a reference input and output embedded); copy its output into `models/`. The implementation
configuration (the `implementation.json` of the workflow) is applied there, at export: ALADIN reads each
layer's `implementation` attribute from the QONNX file. The names are:

| File | Precision, chosen per layer |
|---|---|
| `<model>_case 1.onnx` | Mixed 4 and 8 bit (`mobilenet_v1`: 8 bit everywhere) |
| `<model>_case 2.onnx` | 4 bit, with a few layers at 8 bit |
| `<model>_case 3.onnx` | Mixed 2, 4 and 8-bit weights, 4 and 8-bit activations |
| `DummyConv_<implementation>.onnx` | A small convolution + fully connected network, for quick checks |

with `<model>` one of `vgg`, `resnet`, `mobilenet_v1`, `shufflenet`, `efficientnet`. The exact
bit width and implementation of every layer is in the model (and in step 1's output).
Other QONNX models work too, as long as every layer has an `implementation` attribute.

`models/toy/` holds untrained models for the data-movement operations, from model_zoo's
`export_toy.py` (8 and 4 bit each): `ToyConcat`, `ToySplit`, `ToyShuffle`, `ToyShuffleV2` (one
ShuffleNetV2 unit of each kind) and `ToyShuffleNetV2` (a whole ShuffleNetV2 at the stages and widths
of `shufflenet`). The tests use them; they are not in the default `--models`.

The workflow (`scripts/experiment.py`)
--------------------------------------

From the repository root, on the host:

```
./aladin-docker.sh python scripts/experiment.py --model "resnet_case 1" --platform 1 2 3
./aladin-docker.sh python scripts/experiment.py --model all --run-on board
```

| Option | Meaning |
|---|---|
| `--model` | Model names in `models/` (`.onnx` optional), or `all` |
| `--platform` | `1`: 8 cores with 512 KB of L2, `2`: 4 cores with 320 KB, `3`: 2 cores with 256 KB, all with 64 KB of L1 (default `1`) |
| `--hardware` | `PULP_L2` (default): everything in L2, no L3; GVSoC or the ZCU102; the only target for channel Concat / Split / ChannelShuffle (see below). `PULP_gvsoc`: weights and inputs in L3 (HyperRAM/flash), GVSoC only |
| `--run-on` | Step 4 on `gvsoc` (default), on the `board`, or `none` |
| `--verbose` | `Perf_final` (default) only measures: use it for the latency. `Check_all+Perf_final` also checks every layer against the integer reference; the checks run outside the cycle counts but still shift the per-layer cycles (up to ~4% on GVSoC, ~10% on the board, on the smallest layers), so use it for correctness; the tests (`pytest`) already check every layer bit-exact |
| `--debug` | Build for the debugger (see [Debug builds](#debug-builds)); not for latency |
| `--no-fit-reserve` | Skip measuring how much L2 the program takes before generating (see step 2) |
| `--models-dir`, `--output` | Where the models are (`models`) and where the CSV files go (`output`) |

Each model × platform runs steps 1 to 4 in turn; one that fails (e.g. a model that does not fit the
L2 without L3) is reported and the others go on.

Channel **Concat**, **Split** and **ChannelShuffle** (inputs quantized alike, checked by the frontend)
take no spare buffers on `PULP_L2` (`dory/Hardware_targets/PULP/Common/views.py`):
- a concat's inputs are produced straight into its output, a split's outputs are channel ranges of its
  input; neither runs at all, the layers around them read and write those ranges with strided DMA;
- a channel shuffle is a layer that runs in place, a pass of the tensor through L1;
- a concat can land where one of its inputs already is: a ShuffleNetV2 stride-1 unit runs in one buffer,
  its branch writing over the half of the split it has finished reading.

Every placement is checked: two tensors share bytes only at different times. Where they would not, the
shuffle runs out of place or a concat input is copied (a `Copy` layer), automatically. The L3 target
(`PULP_gvsoc`) refuses these operations.

`num_cores` must be 2, 4 or 8. `L1_capacity` and `L2_capacity` are the budgets DORY tiles for, not
the sizes of the simulated chip or of the FPGA, which have 64 KB of L1 and 512 KB of L2: smaller
values emulate a smaller platform; larger ones do not fit (at link time or at run time). Changing the
real sizes means changing the GVSoC configuration and linker script of the SDK, or the FPGA design.

The steps write:

| Step | Output |
|---|---|
| 1. Implementation-aware model | `output/STEP1_<model file name>.csv` (e.g. `STEP1_resnet_case 1.csv`): MACs, memory, BOPs and implementation per layer |
| 2. Code generation | `application/`: the C application; `logs/`: DORY's graphs at every stage. It measures what the program really takes in L2 on a build (`PULP_gvsoc`: on a GVSoC run) and regenerates with it |
| 3. Platform-aware model | `output/STEP2_<model>_platform <n>_latency.csv`: the predicted latency per layer, calibrated on the measurements of step 4 when they exist |
| 4. Measurement | The run's output, checked bit-exact layer by layer; `output/STEP3_paltform <n>_<model>.csv`: measured cycles and tiling per layer |

`notebooks/plot.ipynb` reads these CSV files and saves the figures in `output/images/`. It runs on
the host, in any Jupyter kernel with pandas, NumPy and Matplotlib; it moves to the repository root by
itself.

Running a generated application
-------------------------------

The script does this for you; by hand, from the host:

```
./aladin-docker.sh make -C application clean all run platform=gvsoc           # on GVSoC
./aladin-docker.sh make -C application clean all run platform=gvsoc VCD=1     # with traces (BUILD/PULP/GCC_RISCV/all.vcd, FST format)
./aladin-docker.sh make -C application clean all run platform=fpga            # on PULP on the ZCU102 (PULP_L2 applications only)
./aladin-docker.sh make -C application clean all run platform=gvsoc DEBUG=1   # the debug build (see below)
```

The number of cores is the one DORY generated for (`CORE` defaults to it; another value is a
compile-time error). The application prints, per layer, `PERF_LOG,<layer>,<MACs>,<cycles>,...`,
and with `Check_all` the checksum of every layer's input, weights and output (`OK` / `Failed`);
`DORY: end of run` marks the end.

From Python, in the image (all in `dory/Utils/`):

```python
from dory.Utils.gvsoc import run_gvsoc, run_board, measure_code_reserve
from dory.Utils.integer_reference import check_output

stdout = run_gvsoc("./application", num_cores=8)       # or run_board(...) on the ZCU102
failures = check_output(stdout, graph, tensors)          # [] when bit-exact
```

Both raise on a build error, on a hang (with the last output) and on an error the application
reports itself (e.g. `ERROR: DORY stack of core ...` or `ERROR: DORY L2 buffer out of memory`).

How much each core works, from GVSoC's traces, for applications generated with different core
counts:
```
./aladin-docker.sh python -m dory.Utils.core_utilization app8 app4 app2 --cores 8 4 2 --plot cores.png
```

Running on the ZCU102
---------------------

PULP runs on the Xilinx ZCU102 with a bitstream built by the separate hardware repository,
`pulp-zcu102`, which also programs the FPGA and provides the debug server. The board runs
`PULP_L2` applications only (it has no L3), at 10 MHz; cycle counts do not depend on the clock.

**Once per power-on** (on the host, in `pulp-zcu102`):
```
make program
```
The bitstream must include the `pulp_soc` patch `0002-cluster-to-soc-cdc-reset-follows-cluster-ctrl`:
the generated applications reset the cluster at the start of every run, which older bitstreams do
not support (the second program hangs).

**Runs** go over the board's USB-UART: `scripts/experiment.py --run-on board`, `run_board(...)`, or
`make clean all run platform=fpga`, through `aladin-docker.sh` (which passes the USB-UARTs in; close
the serial monitor first, only one program can hold the port). When a run ends, the
application returns PULP to its UART boot ROM, so any number of runs, of any applications, follow
each other without a reset. After a hang or an application error, press **CPU_RESET** (or run
`make program` again).

**Debugging** happens on the host: the debug server (OpenOCD on the board's USB-JTAG, J2) and
`gdb-multiarch` (version 12 or later) run there. In VS Code on the host, with the C/C++ extension:

1. Terminal → Run Task → **zcu102: serial monitor**, to see the application's output;
2. **F5** → "ZCU102: debug app": it builds the debug build of `application/` in the image
   (`aladin-docker.sh`), starts OpenOCD, loads the program over JTAG and stops at `main()`.

The debugger sees PULP's fabric controller (`main.c` and the network control in `network.c`), not
yet the cluster cores that run the layers. `pulp-zcu102` is expected in `~/projects/pulp-zcu102`
(see `.vscode/tasks.json`). Details of the board side: `fpga-zcu102/README.md` and the
`pulp-zcu102` repository.

Debug builds
------------

`DEBUG=1` (`make ... DEBUG=1`, or `--debug` for the script) compiles DORY's own code (main,
network, layers, DMA and utilities) without optimization, so that a debugger follows its source
lines and shows every variable. The PULP SDK and the pulp-nn-mixed kernels stay optimized: they
cannot be built at `-O0`. The debug build goes to its own directory, `BUILD/PULP/GCC_RISCV/debug/`,
next to the optimized one used for measurements, and gives the same results. Its code is larger:
an L2-only application may no longer fit (the linker says so), and `PULP_gvsoc` needs a larger
code reserve (the script starts from 300000 bytes and measures it).

Tests
-----

From the repository root, on the host:

```
./aladin-docker.sh pytest -n 8                       # everything, on 8 parallel workers (about 6 minutes)
./aladin-docker.sh pytest -m "not gvsoc"             # code generation and integer reference vs QONNX only
./aladin-docker.sh pytest -k "resnet and p0"         # a subset; p0, p1, p2 are platforms 1, 2, 3
./aladin-docker.sh pytest tests --models DIR         # other models (DIR inside the repository)
./aladin-docker.sh pytest tests --board -m board     # on the ZCU102 (programmed, PULP in its boot ROM); not with -n
```

For every model and platform they check that the integer reference agrees with QONNX, that the
application is generated (tiles fit the memories, L1 and L2 layouts included), and that it runs
bit-exact on GVSoC, with L3 and L2-only; plus the memory allocators, the cluster stack check, the
debug build, the core utilization, the placement of concat / split / shuffle (on the toy models,
GVSoC too) and, with `--board`, consecutive runs and the toy models on the board. Every change to the
tiler, the templates, the kernels or the memory sizing should keep them passing.

The toolchain's GCC 7.1.1 sometimes crashes during the link ("internal compiler error: Segmentation
fault"), more often the more builds run at once; the runner retries once. A GVSoC test failing that
way passes when rerun.

Reference
--------------
*We are NOT the developers of DORY project*, however if you are interested please consider to cite also their paper: https://ieeexplore.ieee.org/document/9381618 (preprint available also at https://arxiv.org/abs/2008.07127)
```
@article{burrello2020dory,
  author={A. {Burrello} and A. {Garofalo} and N. {Bruschi} and G. {Tagliavini} and D. {Rossi} and F. {Conti}},
  journal={IEEE Transactions on Computers}, 
  title={DORY: Automatic End-to-End Deployment of Real-World DNNs on Low-Cost IoT MCUs}, 
  year={2021},
  volume={},
  number={},
  pages={1-1},
  doi={10.1109/TC.2021.3066883}
}
```

Contributors
--------------
+ **Tommaso Baldi**, *SSSA*, [email](mailto:tommaso.baldi@santannapisa.it)


### License
This project and DORY are released under Apache 2.0, see the LICENSE file in the root of this repository for details.

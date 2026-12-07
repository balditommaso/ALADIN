# PULP on the ZCU102 FPGA

Scripts that run DORY applications on an FPGA prototype of PULP on a Xilinx ZCU102
(`make run platform=fpga`, or `scripts/experiment.py --run-on board`). The bitstream is not part of this artifact.

| File | What it is |
|---|---|
| `run-zcu102.sh` | Called by `make run platform=fpga`: loads an ELF through the UART boot ROM and prints its output |
| `pulp-uartboot.py` | The UART loader and monitor |
| `build-sdk-test.sh` | Builds a pulp-sdk test program for the FPGA, in the Docker image |

The FPGA runs at a fixed 10 MHz without L3 (code and data in L2 only), on RV32IMC + XpulpV2 cores.
`.devcontainer/pulp-sdk-0001-fpga-fixed-frequencies.patch`, applied by the Dockerfile, makes pulp-sdk use this
fixed frequency (`-DARCHI_FPGA_FREQUENCY=10000000`). Cycle counts come from the performance counters and, since
all memories are on-chip, do not depend on the clock frequency.

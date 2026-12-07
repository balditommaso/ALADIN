ALADIN: Accuracy–Latency–Aware Design-space Inference Analysis for Embedded AI Accelerators
==========================================================================================

This repository is the artifact of a paper under double-blind review and is anonymized for it.
ALADIN is built on the open-source DORY deployment framework, whose structure and license headers it keeps.

ALADIN takes a mixed-precision quantized network in QONNX format, whose layers carry an `implementation`
attribute (`default`, `lut`, `thresholds`), and, for a PULP cluster configuration (cores, L1, L2):

1. builds the implementation-aware model: MACs, BOPs and memory of every layer;
2. generates the C application with DORY, using the pulp-nn-mixed kernels;
3. estimates the latency of every layer from the generated tiling (platform-aware model), calibrated on
   measurements when they exist;
4. optionally runs the application on the GVSoC simulator or on PULP on a ZCU102 FPGA, and checks every layer
   bit-exact against an integer reference.

Repository layout
-----------------

| Path | Content |
|---|---|
| `scripts/` | `experiment.py` (steps 1–4), `characterize.py`, `calibrate.py`, `estimate.py`, `plots.py` |
| `dory/Frontend_frameworks/QONNX/` | QONNX frontend: `transformations/aladin_trace_model.py` is step 1, `transformations/aladin_latency/` the latency model and the platform characterizations (`characterization/*.json`) |
| `dory/Hardware_targets/PULP/` | PULP targets (`PULP_L2`, `PULP_gvsoc`), tiler, C templates, and the kernel library `Backend_Kernels/pulp-nn-mixed`, including the LUT-based kernels |
| `dory/Utils/` | Integer reference and the GVSoC / board runner |
| `fpga-zcu102/` | UART loader and run scripts for the ZCU102 |
| `notebooks/plot.ipynb` | Plots of the CSV results |
| `.devcontainer/` | Docker image: Python environment, PULP SDK, RISC-V toolchain, GVSoC |

Setup
-----

Everything runs in the Docker image, from the repository root:

```
docker build -t aladin-dev .devcontainer    # once: downloads the toolchains and builds the PULP SDK
./aladin-docker.sh                           # a shell in the image
./aladin-docker.sh <command>                 # one command in the image
```

`scripts/experiment.py` reads the QONNX models from `models/` (`<model>_case <n>.onnx`, e.g. `resnet_case 1.onnx`).

Usage
-----

```
# steps 1-4 on GVSoC, platforms 1-3 (CSV results in --output)
./aladin-docker.sh python scripts/experiment.py --model "resnet_case 1" --platform 1 2 3 --output output/campaign/gvsoc

# steps 1-3 only, without measuring
./aladin-docker.sh python scripts/experiment.py --model all --platform 1 2 3 --run-on none

# platform characterization: transfer links, then kernel costs
./aladin-docker.sh python scripts/characterize.py --target gvsoc
./aladin-docker.sh python scripts/characterize.py --target gvsoc --kernels

# calibration and its validation (LONO, platform and cross splits)
./aladin-docker.sh python scripts/calibrate.py --campaign output/campaign/gvsoc
./aladin-docker.sh python scripts/calibrate.py --campaign output/campaign/board --calibrate-from output/campaign/gvsoc

# figures
./aladin-docker.sh python scripts/plots.py --board output/campaign/board --gvsoc output/campaign/gvsoc --output output/figures
```

`--run-on board` runs step 4 on a ZCU102 programmed with the PULP bitstream, which is not part of this artifact.
Each script lists its options with `--help`.

License
-------

Apache 2.0 (`LICENSE.txt`), as DORY.

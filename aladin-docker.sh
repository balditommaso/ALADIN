#!/usr/bin/env bash
# Run a command in the ALADIN Docker image, on this repository, from the host (no devcontainer needed):
#
#   ./aladin-docker.sh python scripts/experiment.py --model "resnet_case 1" --platform 1 --run-on board
#   ./aladin-docker.sh python scripts/calibrate.py --campaign output/campaign/gvsoc
#   ./aladin-docker.sh make -C application all platform=fpga DEBUG=1
#   ./aladin-docker.sh bash                                   # a shell
#
# The repository is mounted at /workspaces/ALADIN (the image's user has uid 1000: the files it writes are yours),
# with the PULP SDK and /dory_env set up as in the devcontainer, and the ZCU102's USB-UARTs (/dev/ttyUSB*, present
# when the container starts). ALADIN_IMAGE: the image (default aladin-dev); build it with
#   docker build -t aladin-dev .devcontainer
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${ALADIN_IMAGE:-aladin-dev}"

args=(--rm -i --cpus=10 --group-add dialout -v "$ROOT":/workspaces/ALADIN -w /workspaces/ALADIN)
[ -t 0 ] && args+=(-t)
for tty in /dev/ttyUSB*; do
    [ -e "$tty" ] && args+=(--device "$tty")
done

# /dory_env/bin first again after the SDK setup, which puts /bin before it (its tools need the venv's Python)
exec docker run "${args[@]}" "$IMAGE" \
    bash -c 'source .devcontainer/pulp_sdk.sh > /dev/null && export PATH=/dory_env/bin:$PATH && exec "$@"' \
    aladin "${@:-bash}"

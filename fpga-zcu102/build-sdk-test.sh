#!/usr/bin/env bash
# Build a pulp-sdk program for the PULP-on-ZCU102 FPGA (hardware repo: pulp-zcu102).
# Runs inside the pulp-sdk Docker image, on a throwaway copy of the SDK with the FPGA patch applied
# (the image itself is not modified).
#
#   PULP_SDK_IMAGE=<image> [EXTRA_CFLAGS=...] ./build-sdk-test.sh <dir inside /pulp-sdk> <out.elf>
#   e.g. ./build-sdk-test.sh tests/hello build/hello-fpga.elf
#        EXTRA_CFLAGS='-DCLUSTER -DNUM_CORES=8' ./build-sdk-test.sh tests/hello build/hello-cluster.elf
#
# PULP_SDK_IMAGE: the ALADIN devcontainer image (pulp-sdk 1f6a59e, pulp-open-nn, riscv-nn-toolchain);
#                 list candidates with: docker images | grep -i aladin
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${PULP_SDK_IMAGE:?set PULP_SDK_IMAGE to the pulp-sdk Docker image (docker images | grep -i aladin)}"
[ $# -eq 2 ] || { sed -n '5,8p' "$0"; exit 1; }
TEST="$1"; OUT="$(realpath -m "$2")"; mkdir -p "$(dirname "$OUT")"
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$HERE/../.devcontainer":/patches:ro -v "$(dirname "$OUT")":/out --entrypoint bash "$IMAGE" -c "
set -e
cp -r /pulp-sdk /tmp/sdk && cd /tmp/sdk
# images built from the current Dockerfile already have the patch: apply it only when it is missing
for p in /patches/pulp-sdk-*.patch; do patch -s -p1 -R -f --dry-run < \$p > /dev/null 2>&1 || patch -s -p1 < \$p; done
source /dory_env/bin/activate; source configs/pulp-open-nn.sh; export PULP_RISCV_GCC_TOOLCHAIN=/riscv-nn-toolchain/
cd $TEST
export APP_CFLAGS='-DARCHI_FPGA_FREQUENCY=10000000 ${EXTRA_CFLAGS:-}'
make clean build platform=fpga io=uart > /out/$(basename "$OUT").log 2>&1 || { tail -20 /out/$(basename "$OUT").log; exit 1; }
cp \$(find BUILD -path '*GCC_RISCV*' -type f -perm -u+x | head -1) /out/$(basename "$OUT")"
echo "built $OUT"

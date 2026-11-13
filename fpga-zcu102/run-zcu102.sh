#!/usr/bin/env bash
# Load an ELF into PULP on the ZCU102 through its UART boot ROM, start it and print its output.
# Called by `make run platform=fpga` of a DORY app; the FPGA must be programmed (pulp-zcu102: make program)
# and PULP in its boot ROM: a completed DORY app returns there by itself; after a hang or an app error, CPU_RESET.
#
#   run-zcu102.sh app.elf [pulp-uartboot.py options, e.g. --until 'DORY: end of run' --timeout 600 --log run.log]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

# In the devcontainer /dev has no node for a USB-UART plugged in on the host; devcontainer.json allows the
# USB-serial major (188), so create the nodes listed in /sys
for tty in /sys/class/tty/ttyUSB*; do
    [ -e "$tty/dev" ] || continue
    node="/dev/$(basename "$tty")"
    if [ ! -e "$node" ]; then
        IFS=: read -r major minor < "$tty/dev"
        sudo mknod -m 666 "$node" c "$major" "$minor"
    fi
done

exec python3 "$HERE/pulp-uartboot.py" "$@"



CORE ?= ${num_cores}
VCD ?= 0
DEBUG ?= 0

APP = main
APP_SRCS := $(wildcard src/*.c)
ifeq ($(DEBUG),1)
# for the debugger (as pulp-zcu102's make sw-debug): DORY's own code (main, network, layers, utils) at -O0, so
# stepping follows its source lines and every variable is visible; pulp-sdk and the pulp-nn-mixed kernels stay at
# -O2, they cannot be built at -O0 (inc/dory_debug.h). No LTO. Its own build directory,
# BUILD/PULP/GCC_RISCV/debug: the -O2 one stays for measurements. Slower; the linker checks it still fits.
build_dir_ext = debug
OPT_FLAGS = -O2 -fno-indirect-inlining -DDORY_DEBUG
else
# -O2 with -fno-indirect-inlining is just as fast as -O3 and reduces code size considerably
# by not inlining of small functions in the management code
OPT_FLAGS = -O2 -fno-indirect-inlining -flto
endif
APP_CFLAGS += -DNUM_CORES=$(CORE) -Iinc $(OPT_FLAGS) -w -g
APP_LDFLAGS += -lm -Wl,--print-memory-usage $(filter -flto,$(OPT_FLAGS)) -g

GAP9_DEFAULT_FLASH_TYPE = DEFAULT_FLASH
GAP9_DEFAULT_RAM_TYPE = DEFAULT_RAM

GAP8_DEFAULT_FLASH_TYPE = HYPERFLASH
GAP8_DEFAULT_RAM_TYPE = HYPERRAM

PULP_DEFAULT_FLASH_TYPE = HYPERFLASH
PULP_DEFAULT_RAM_TYPE = HYPERRAM

FLASH_TYPE ?= $($(TARGET_CHIP_FAMILY)_DEFAULT_FLASH_TYPE)
RAM_TYPE ?= $($(TARGET_CHIP_FAMILY)_DEFAULT_RAM_TYPE)

% if sdk == 'pulp-sdk':
APP_CFLAGS += -DPULP_SDK=1
% if do_flash:
CONFIG_HYPERRAM = 1
CONFIG_HYPERFLASH = 1
% endif

# make clean all run platform=gvsoc   -> GVSoC
# make clean all run platform=fpga    -> PULP on the ZCU102 (fpga-zcu102/README.md): build, then load the ELF
#                                        over the USB-UART and print the output (the FPGA must be programmed)
ifeq ($(platform),fpga)
% if do_flash:
$(error this app reads weights and inputs from L3, which the ZCU102 does not have: generate it with the PULP.PULP_L2 target)
% else:
io = uart
APP_CFLAGS += -DARCHI_FPGA_FREQUENCY=10000000
% endif
endif
% elif sdk == 'gap_sdk':
APP_CFLAGS += -DGAP_SDK=1
% endif
APP_CFLAGS += -DTARGET_CHIP_FAMILY_$(TARGET_CHIP_FAMILY)

ifeq '$(FLASH_TYPE)' 'MRAM'
READFS_FLASH = target/chip/soc/mram
endif

# generate VCD traces only when VCD=1 is passed to make. 
ifeq ($(VCD),1) 
runner_args += --vcd 
endif

APP_CFLAGS += -DFLASH_TYPE=$(FLASH_TYPE) -DUSE_$(FLASH_TYPE) -DUSE_$(RAM_TYPE)
% if blocking_dma:
APP_CFLAGS += -DALWAYS_BLOCK_DMA_TRANSFERS
% endif
% if single_core_dma:
APP_CFLAGS += -DSINGLE_CORE_DMA
% endif

include ${prefix}vars.mk

include $(RULES_DIR)/pmsis_rules.mk
% if sdk == 'pulp-sdk':

# pulp-sdk's libc (printf & co.) without LTO: GCC 7.1.1 crashes compiling it at link time (auto-inc-dec ICE in
# pos_libc_prf, mobilenet_v1_case 1 on platform 2). DORY's code and the kernels keep -flto and the same
# instructions (checked on mobilenet_v1_case 2, platform 2: they only move in memory). The shorter stem wins
# over pulp-sdk's $(TARGET_BUILD_DIR)/$(APP)/%.o rule
$(TARGET_BUILD_DIR)/$(APP)/lib/libc/minimal/%.o: lib/libc/minimal/%.c
	@echo "CC  $< (no LTO)"
	$(V)mkdir -p `dirname $@`
	$(V)$(PULP_CC) -c $< -o $@ -MMD -MP $(filter-out -flto,$(PULP_APP_CFLAGS_$(APP)))
% endif
% if sdk == 'pulp-sdk' and not do_flash:

ifeq ($(platform),fpga)
# replaces pulp-sdk's gapy run (make warns about the overridden recipe); BOARD_ARGS go to pulp-uartboot.py.
# Stops at the end-of-run marker (the app then returns to the boot ROM: the next run, of any app, needs no
# CPU_RESET) or at an "ERROR:" line of the app (stack guard, L2 allocator: PULP then stays stopped, press CPU_RESET).
# BOARD_ARGS=--no-run loads without starting, for the debugger.
BOARD_ARGS ?= --until 'DORY: end of run|ERROR:.*\n' --timeout 600
run:
	${aladin_root}/fpga-zcu102/run-zcu102.sh $(TARGETS) $(BOARD_ARGS)
endif
% endif

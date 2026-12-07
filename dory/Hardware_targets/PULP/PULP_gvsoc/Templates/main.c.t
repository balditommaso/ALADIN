
<%
l3_supported = DORY_HW_graph[0].HW_description['memory']['levels'] > 2
n_inputs = DORY_HW_graph[0].n_test_inputs
single_input = n_inputs == 1
%>\
% if not l3_supported:
#include "${prefix}input.h"
% else:
#include "mem.h"
% endif
#include "${prefix}network.h"

#include "pmsis.h"
#include "dory_debug.h"         // last: make DEBUG=1 compiles what follows at -O0

% if not l3_supported:
// L2-only: a static activation buffer of exactly the peak network.c allocates in it (computed by DORY), so that
// the linker checks code + constants + input + activations against the L2 at build time
PI_L2 static uint8_t l2_buffer[${l2_buffer_size}] __attribute__((aligned(4)));

% endif
% if verbose:
#define VERBOSE 1
% endif

% if sdk == 'pulp-sdk':
unsigned int PMU_set_voltage(unsigned int Voltage, unsigned int CheckFrequencies) {
  return 0;
}

#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
// ZCU102 (pulp-zcu102's UART boot ROM): when the run ends, go back to the boot ROM, so that the next program (this
// one or another) loads without pressing CPU_RESET; network.c resets the cluster before opening it, since nothing
// else does between programs. First let the UART send the last characters, as the
// boot ROM itself does before jumping to a program: the uDMA TX channel idle, then the UART idle for several reads
// (its STATUS comes from another clock domain). The boot ROM re-initializes stack, trap vector and UART.
#define ZCU102_BOOTROM_ENTRY 0x1A000080        // FC reset address, in the boot ROM
#define ZCU102_UART_TX_CFG   0x1A102098        // uDMA UART (uDMA 0x1A102000 + 0x80): TX channel config
#define ZCU102_UART_STATUS   0x1A1020A0        //                                     status, bit 0 = TX busy
static void return_to_bootrom(void)
{
  while (*(volatile uint32_t *)ZCU102_UART_TX_CFG & (3 << 4))     // TX channel enabled or pending
    ;
  for (int idle = 0; idle < 32;)
    idle = (*(volatile uint32_t *)ZCU102_UART_STATUS & 1) ? 0 : idle + 1;
  __asm__ volatile("csrci mstatus, 8\n\tfence\n\tjr %0" : : "r"(ZCU102_BOOTROM_ENTRY) : "memory");
  __builtin_unreachable();
}
#endif
% endif


void application(void * arg) 
{
  /*
      Opening of Filesystem and Ram
  */
% if l3_supported:
  mem_init();
  ${prefix}network_initialize();
% endif
% if l3_supported:
  /*
    Allocating space for input
  */
  void *l2_buffer = pi_l2_malloc(${l2_buffer_size});
  if (NULL == l2_buffer)
  {
#ifdef VERBOSE
    printf("ERROR: L2 buffer allocation failed.\n");
#endif
    pmsis_exit(-1);
  }
% endif
  // always printed: dory.Utils.gvsoc.measure_code_reserve reads where the buffer lands
  printf("\nL2 Buffer alloc initial\t@ 0x%08x:\tOk\n", (unsigned int)l2_buffer);
  size_t l2_input_size = ${int(DORY_HW_graph[0].tiling_dimensions["L2"]["input_activation_memory"])};
  size_t input_size = 1000000;
  int initial_dir = 1;
% if l3_supported:
  void *ram_input = ram_malloc(input_size);
% endif
% if not single_input:
## multiple input
  for (int exec = 0; exec < ${n_inputs}; exec++) 
  {
% if l3_supported:
    load_file_to_ram(ram_input, ${prefix}Input_names[exec]);
    ram_read(l2_buffer, ram_input, l2_input_size);
% endif
    // run the inference
    ${prefix}network_run(l2_buffer, ${l2_buffer_size}, l2_buffer, ${"0" if single_input else "exec"}, initial_dir${f", {prefix}L2_input_h{' + exec * l2_input_size' if not single_input else ''}" if not l3_supported else ""});
  }
% else:
## single input
% if l3_supported:
  load_file_to_ram(ram_input, "${prefix}inputs.hex");
  ram_read(l2_buffer, ram_input, l2_input_size);
% endif

  // run the inference
  ${prefix}network_run(l2_buffer, ${l2_buffer_size}, l2_buffer, ${"0" if single_input else "exec"}, initial_dir${f", {prefix}L2_input_h{' + exec * l2_input_size' if not single_input else ''}" if not l3_supported else ""});
% endif

% if l3_supported:
  ram_free(ram_input, input_size);
  ${prefix}network_terminate();
% endif
% if l3_supported:
  pi_l2_free(l2_buffer, ${l2_buffer_size});
% endif
  // end-of-run marker: `make run platform=fpga` stops reading the ZCU102's UART when it sees it
  printf("DORY: end of run\n");
% if sdk == 'pulp-sdk':
#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
  return_to_bootrom();          // ready for the next run, without CPU_RESET
#endif
% endif
}

int main () {
#ifndef TARGET_CHIP_FAMILY_GAP9
  PMU_set_voltage(1000, 0);
#else
  pi_pmu_voltage_set(PI_PMU_VOLTAGE_DOMAIN_CHIP, PI_PMU_VOLT_800);
#endif
  pi_time_wait_us(10000);
  pi_freq_set(PI_FREQ_DOMAIN_FC, ${fc_frequency});
  pi_time_wait_us(10000);
  pi_freq_set(PI_FREQ_DOMAIN_CL, ${cl_frequency});
  pi_time_wait_us(10000);
% if periph_frequency is not None:
  pi_freq_set(PI_FREQ_DOMAIN_PERIPH, ${periph_frequency});
  pi_time_wait_us(10000);
% endif

% if sdk == 'pulp-sdk':
  #if __PLATFORM__ == ARCHI_PLATFORM_FPGA && defined(ICACHE_PREFETCH)   // not defined for pulp-open (ZCU102)
    *(int*)(ICACHE_PREFETCH) = 0xFFFF;
  #endif
% endif

  pmsis_kickoff((void*)application);
  return 0;
}

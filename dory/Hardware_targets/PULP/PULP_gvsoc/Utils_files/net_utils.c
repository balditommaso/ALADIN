#include "net_utils.h"
#include "pmsis.h"
#include "dory_debug.h"         // last: make DEBUG=1 compiles what follows at -O0

void print_perf(const char *name, const int cycles, const int macs) 
{
  float perf = (float) macs / cycles;
  printf("\n%s performance:\n", name);
  printf("  - num cycles: %d\n", cycles);
  printf("  - MACs: %d\n", macs );
  printf("  - MAC/cycle: %g\n", perf);
  printf("  - n. of Cores: %d\n\n", NUM_CORES);
}

void log_perf_csv(const char *layer_name, const int cycles, const int macs)
{
  float perf = (float) macs / cycles;
  printf("PERF_LOG,%s,%d,%d,%.6f,%d\n",
         layer_name, macs, cycles, perf, NUM_CORES);
}

uint32_t checksum_sum(const uint8_t *d, size_t size, size_t channels_byte, size_t stride_c_byte)
{
  uint32_t sum = 0;
  if (stride_c_byte == 0)                   // contiguous
    for (int i = 0; i < size; i++) sum += d[i];
  else                                      // a channel view: channels_byte of every stride_c_byte bytes
    for (int p = 0; p < size / channels_byte; p++)
      for (int i = 0; i < channels_byte; i++) sum += d[p * stride_c_byte + i];
  return sum;
}

void checksum_report(const char *name, uint32_t sum, uint32_t sum_true)
{
  printf("Checking %s: Checksum ", name);
  if (sum_true == sum)
    printf("OK\n");
  else if (sum_true == -1)
    printf("sum: %d\n", sum);
  else
    printf("Failed: true [%u] vs. calculated [%u]\n", sum_true, sum);
}

#define DORY_STACK_PATTERN 0xA5A5A5A5
#define DORY_STACK_GUARD   64          // bytes at the bottom of every stack that must stay untouched

static int stacks_bytes(const struct pi_cluster_task *task)
{
  return task->stack_size + (task->nb_cores - 1) * task->slave_stack_size;
}

int dory_stacks_alloc(struct pi_device *cluster, struct pi_cluster_task *task)
{
  uint32_t *stacks = pi_cl_l1_malloc(cluster, stacks_bytes(task));
  if (stacks == NULL)
    return -1;
  for (int i = 0; i < stacks_bytes(task) / 4; i++)
    stacks[i] = DORY_STACK_PATTERN;
  task->stacks = stacks;
  return 0;
}

// bytes of a stack its core wrote: from the top down to the deepest word that lost the pattern
static int stack_used(const uint32_t *bottom, int size)
{
  int untouched = 0;
  while (untouched < size / 4 && bottom[untouched] == DORY_STACK_PATTERN)
    untouched++;
  return size - 4 * untouched;
}

void dory_stacks_free(struct pi_device *cluster, struct pi_cluster_task *task, int verbose)
{
  // runtime layout (pulpos pe-eu-v3.S): core 0's stack, then core k's at stack_size + (k - 1) * slave_stack_size
  uint8_t *stacks = task->stacks;
  int peak_slaves = 0, peak_core0 = 0;
  for (int core = 0; core < task->nb_cores; core++)
  {
    int size = core ? task->slave_stack_size : task->stack_size;
    int offset = core ? task->stack_size + (core - 1) * task->slave_stack_size : 0;
    int used = stack_used((const uint32_t *)(stacks + offset), size);
    if (used > size - DORY_STACK_GUARD)
    {
      printf("ERROR: DORY stack of core %d used %d of %d bytes, into its last %d: raise it in HW_description.json\n",
             core, used, size, DORY_STACK_GUARD);
      pmsis_exit(-1);
    }
    if (core == 0)
      peak_core0 = used;
    else if (used > peak_slaves)
      peak_slaves = used;
  }
  if (verbose)
  {
    printf("DORY stack peak: core 0 %d of %d bytes", peak_core0, task->stack_size);
    if (task->nb_cores > 1)
      printf(", cores 1-%d %d of %d bytes", task->nb_cores - 1, peak_slaves, task->slave_stack_size);
    printf("\n");
  }
  pi_cl_l1_free(cluster, task->stacks, stacks_bytes(task));
  task->stacks = NULL;
}

void print_layer_args(unsigned int *args)
{
  printf("===== Args dump =====\n");
  printf("l3_x         = 0x%08X\n", args[0]);
  printf("l3_y         = 0x%08X\n", args[1]);
  printf("l3_W         = 0x%08X\n", args[2]);
  printf("l2_x         = 0x%08X\n", args[3]);
  printf("l2_x_2       = 0x%08X\n", args[4]);
  printf("l2_y         = 0x%08X\n", args[5]);
  printf("l2_W         = 0x%08X\n", args[6]);
  printf("l1_buffer    = 0x%08X\n", args[7]);
  printf("hyperram     = 0x%08X\n", args[8]);
  printf("out_mult_in  = %u\n", args[9]);
  printf("out_shift_in = %u\n", args[10]);
  printf("======================\n");
}

void print_DMA_transfer(DMA_copy *copy, const char *label, unsigned L2_base_addr, unsigned L1_base_addr)
{ 
  char direction[10];
  if (copy->dir == 0)
    sprintf(direction, "L1 -> L2");
  else
    sprintf(direction, "L2 -> L1");

  unsigned int length = copy->length_1d_copy * copy->number_of_1d_copies * copy->number_of_2d_copies;
  printf("\n %s DMA transfer\t%u bytes dir: %s\n L2: 0x%08X + %u \n L1: 0x%08X + %u \n", 
    label, length, direction, L2_base_addr, ((unsigned)copy->ext - L2_base_addr), L1_base_addr, ((unsigned)copy->loc - L1_base_addr));
}

void debug_print_tensor(const DMA_copy *copy, const char *label, size_t max_elems)
{
  const uint8_t *ptr = NULL;
  if (copy-> dir)
    ptr = copy->loc;
  else
    ptr = copy->ext;

  size_t length = copy->length_1d_copy * copy->number_of_1d_copies * copy->number_of_2d_copies;

  printf("===== Dump of %s =====\n", label);
  printf("Address: %p | Length (bytes): %zu\n", ptr, length);
  size_t limit = (length < max_elems) ? length : max_elems;
  for (size_t i = 0; i < limit; i++)
  {
    printf("%02X ", ptr[i]);
    if ((i + 1) % 20 == 0)
      printf("\n");
  }
  if (limit % 20 != 0)
    printf("\n");

  if (length > max_elems)
    printf("... (showing first %zu of %zu bytes)\n", max_elems, length);
}

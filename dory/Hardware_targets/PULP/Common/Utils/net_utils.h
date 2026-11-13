#ifndef __PERF_UTILS_H__
#define __PERF_UTILS_H__
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "dory_dma.h"

typedef struct {
  unsigned int L3_input;
  unsigned int L3_output;
  unsigned int L3_after_weights;
  unsigned int L2_input;
  unsigned int bypass;
  unsigned int L2_output;
  unsigned int L2_weights;
  unsigned int L1_buffer;
  unsigned int ram;
  unsigned int out_mult;
  unsigned int out_shift;
  unsigned int layer_id;
} layer_args_t;

struct pi_device;
struct pi_cluster_task;

// The cluster stacks (task->stack_size for core 0, task->slave_stack_size for each of the other task->nb_cores - 1),
// allocated by DORY in L1 and filled with a pattern; after the run, dory_stacks_free stops the app if a core wrote
// into the last 64 bytes of its stack (an overflow corrupts the neighbouring one), prints the peaks if verbose,
// and frees them.
int dory_stacks_alloc(struct pi_device *cluster, struct pi_cluster_task *task);
void dory_stacks_free(struct pi_device *cluster, struct pi_cluster_task *task, int verbose);

void print_perf(const char *name, const int cycles, const int macs);
// the sum of the bytes of a tensor: `size` bytes in pixels of channels_byte, stride_c_byte apart (a channel view,
// PULP_L2: Concat / Split without copies); stride_c_byte 0: contiguous. Computed between layers, reported after the
// run (network.c: no printf between two measured layers)
uint32_t checksum_sum(const uint8_t *d, size_t size, size_t channels_byte, size_t stride_c_byte);
// prints "Checking <name>: Checksum OK" (or Failed, with both sums)
void checksum_report(const char *name, uint32_t sum, uint32_t sum_true);
void print_layer_args(unsigned int *args);
void debug_print_tensor(const DMA_copy *copy, const char *label, size_t max_elems);
void print_DMA_transfer(DMA_copy *copy, const char *label, unsigned L2_base_addr, unsigned L1_base_addr);
void log_perf_csv(const char *layer_name, const int cycles, const int macs);

#endif

/*
 * ${func_name}: ${"channel shuffle, " + str(groups) + " groups" if flag_shuffle else "copy"} of ${nif} channels at ${x_data_size_byte} bits,
 * ${x_h}x${x_w} pixels (PULP_L2, Common/views.py). Rows of ${x_tile_size_h} pixels: L2 -> L1, ${"permuted into an output tile, " if flag_shuffle else ""}L1 -> L2,
 * ${"double buffered: the next rows come in while these go out" if double_buffering > 1 else "single buffered (no room in L1 for a second tile)"}. A tile's pixels are all in L1 before any is written
 * back, the rows coming in are never the rows going out, and no data moves to another pixel: the output may be the
 * input's own bytes (an in-place shuffle). In and out may be channel views of larger tensors: each pixel is
 * ${x_stride_c_byte} B apart in the input, ${y_stride_c_byte} B in the output, ${x_tile_size_nif_byte} B of it moved.
 */
#include "${func_name}.h"
#include "pmsis.h"
#include "dory_dma.h"
#include "dory_debug.h"         // last: make DEBUG=1 compiles what follows at -O0

void ${func_name}(void *args)
{
  unsigned int *real_arg = (unsigned int *) args;
  uint8_t *l2_x = (uint8_t *) real_arg[3];
  uint8_t *l2_y = (uint8_t *) real_arg[5];
  // input tiles [0, ${double_buffering}T)${f", output tiles [{double_buffering}T, {2 * double_buffering}T)" if flag_shuffle else ""}, T = ${x_tile_size_byte} B
  uint8_t *l1_buffer = (uint8_t *) real_arg[7];

  DMA_copy DMA_copy_x, DMA_copy_y;
  int dma_id = dory_dma_allocate();
  DMA_copy_x.hwc_to_chw = 0;
  DMA_copy_x.stride_2d = ${x_stride_w_byte};
  DMA_copy_x.stride_1d = ${x_stride_c_byte};
  DMA_copy_x.number_of_1d_copies = ${x_w};
  DMA_copy_x.length_1d_copy = ${x_tile_size_nif_byte};
  DMA_copy_x.dir = 1;           // L2 -> L1
  DMA_copy_x.tid = dma_id;
  DMA_copy_y.hwc_to_chw = 0;
  DMA_copy_y.stride_2d = ${y_stride_w_byte};
  DMA_copy_y.stride_1d = ${y_stride_c_byte};
  DMA_copy_y.number_of_1d_copies = ${x_w};
  DMA_copy_y.length_1d_copy = ${x_tile_size_nif_byte};
  DMA_copy_y.dir = 0;           // L1 -> L2
  DMA_copy_y.tid = dma_id;

% if double_buffering > 1:
  // the first rows
  DMA_copy_x.ext = l2_x;
  DMA_copy_x.loc = l1_buffer;
  DMA_copy_x.number_of_2d_copies = ${min(x_tile_size_h, x_h)};
  dory_dma_memcpy_async(&DMA_copy_x);
% endif
  for (int t = 0, row = 0; row < ${x_h}; t++, row += ${x_tile_size_h})
  {
    int rows = ${x_h} - row < ${x_tile_size_h} ? ${x_h} - row : ${x_tile_size_h};
    uint8_t *x = l1_buffer + (t % ${double_buffering}) * ${x_tile_size_byte};
% if flag_shuffle:
    uint8_t *y = l1_buffer + ${double_buffering * x_tile_size_byte} + (t % ${double_buffering}) * ${x_tile_size_byte};
% else:
    uint8_t *y = x;             // a copy goes back out as it came in
% endif
% if double_buffering == 1:
    if (t > 0)                  // the previous rows are out: the tile is free
    {
      dory_dma_barrier(&DMA_copy_y);
      pi_cl_team_barrier(0);
    }
    DMA_copy_x.ext = l2_x + row * ${x_stride_w_byte};
    DMA_copy_x.loc = x;
    DMA_copy_x.number_of_2d_copies = rows;
    dory_dma_memcpy_async(&DMA_copy_x);
% endif
    // waits for these rows to be in and for the previous ones to be out (one DMA id): the other tiles are free
    dory_dma_barrier(&DMA_copy_x);
    pi_cl_team_barrier(0);
% if double_buffering > 1:
    if (row + ${x_tile_size_h} < ${x_h})
    {
      DMA_copy_x.ext = l2_x + (row + ${x_tile_size_h}) * ${x_stride_w_byte};
      DMA_copy_x.loc = l1_buffer + ((t + 1) % ${double_buffering}) * ${x_tile_size_byte};
      DMA_copy_x.number_of_2d_copies = ${x_h} - row - ${x_tile_size_h} < ${x_tile_size_h} ? ${x_h} - row - ${x_tile_size_h} : ${x_tile_size_h};
      dory_dma_memcpy_async(&DMA_copy_x);
    }
% endif
% if flag_shuffle:
    // output channel o = j * ${groups} + i is input channel i * ${nif // groups} + j, as integer_reference; the
    // cores take one slice of the tile's pixels each
    int pixels = rows * ${x_w};
    int chunk = (pixels + NUM_CORES - 1) / NUM_CORES;
    int start = pi_core_id() * chunk;
    int stop = start + chunk < pixels ? start + chunk : pixels;
    for (int p = start; p < stop; p++)
    {
      const uint8_t *in = x + p * ${x_tile_size_nif_byte};
      uint8_t *out = y + p * ${x_tile_size_nif_byte};
% if x_data_size_byte == 8:
      for (int i = 0; i < ${groups}; i++)
        for (int j = 0; j < ${nif // groups}; j++)
          out[j * ${groups} + i] = in[i * ${nif // groups} + j];
% else:
      // ${8 // x_data_size_byte} channels per byte, the first in the low bits (HW_node._compress)
      for (int byte = 0; byte < ${x_tile_size_nif_byte}; byte++)
      {
        uint8_t value = 0;
        for (int k = 0; k < ${8 // x_data_size_byte}; k++)
        {
          int o = byte * ${8 // x_data_size_byte} + k;
          int s = (o % ${groups}) * ${nif // groups} + o / ${groups};
          value |= ((in[s / ${8 // x_data_size_byte}] >> ((s % ${8 // x_data_size_byte}) * ${x_data_size_byte})) & ${(1 << x_data_size_byte) - 1}) << (k * ${x_data_size_byte});
        }
        out[byte] = value;
      }
% endif
    }
    pi_cl_team_barrier(0);
% endif
    DMA_copy_y.ext = l2_y + row * ${y_stride_w_byte};
    DMA_copy_y.loc = y;
    DMA_copy_y.number_of_2d_copies = rows;
    dory_dma_memcpy_async(&DMA_copy_y);
  }
  dory_dma_barrier(&DMA_copy_y);
  pi_cl_team_barrier(0);
  dory_dma_free(&DMA_copy_y);
}

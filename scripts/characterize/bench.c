/*
 * Microbenchmark of the transfer links of ALADIN's latency model (scripts/characterize.py fits it into the
 * characterization file): the cycles of one request of D bytes on each link, issued by cluster core 0 with DORY's own
 * calls, L2 <-> L1 through dory_dma (as the layers), L3 <-> L2 through cl_ram_read / cl_ram_write (mem.c, as network.c
 * and the L3 layers). BENCH_L3: the platform has an L3 (GVSoC's HyperRAM; the ZCU102 has none). Also the control
 * costs of the model (ControlCostModel), as DORY's code pays them: a layer's dispatch (network.c's execute_layer_fork:
 * L1 buffer allocation, fork of all the cores, free), a team barrier, a DMA id's allocation and release, a kernel
 * invocation (a call with the arguments of pulp_nn_conv_*), and the parts of an L2 <-> L1 request that the link's
 * fit cannot separate: its issue (dory_dma_memcpy_async of one 1D command) and a wait (dory_dma_barrier) that finds
 * it complete. "timer" is an empty measurement, the cost of the counter itself. Prints
 * "BENCH,<link>,<bytes>,<cycles>" and "CONTROL,<cost>,<cycles>" for every repetition after all of them: nothing is
 * printed while measuring.
 */
#include "pmsis.h"
#include "dory_dma.h"
#ifdef BENCH_L3
#include "mem.h"
#endif

#define MAX_BYTES 16384
#define REPS 4
static const int sizes[] = {16, 64, 256, 1024, 2048, 4096, 8192, 16384};
#define N_SIZES (sizeof(sizes) / sizeof(sizes[0]))
enum { L2_L1, L1_L2, L3_L2, L2_L3, N_LINKS };
static const char *names[N_LINKS] = {"L2->L1", "L1->L2", "L3->L2", "L2->L3"};
static int cycles[N_LINKS][N_SIZES][REPS];

typedef struct { void *l1, *l2, *l3; } buffers_t;

#define LAYER_L1_BYTES 32768        // a layer's L1 buffer (network.c allocates one per layer)
#define BARRIERS 16
enum { DISPATCH, FORK, FORK_BARRIERS, DMA_ALLOCATE, DMA_FREE, TIMER, KERNEL_CALL, ISSUE_IN, WAIT_IN, ISSUE_OUT,
       WAIT_OUT, N_CONTROL };
static const char *control_names[N_CONTROL] = {"layer_dispatch", "fork", "fork_barriers", "dma_allocate", "dma_free",
                                               "timer", "kernel_call", "issue L2->L1", "wait L2->L1",
                                               "issue L1->L2", "wait L1->L2"};
static int control[N_CONTROL][REPS];

static void empty(void *arg) {}

// a kernel that does nothing, with the parameters of pulp_nn_conv_* (7 pointers, then 16 + 2 scalars: 8 in registers,
// the rest on the stack). Not inlined, cloned or reduced to fewer parameters (externally visible, also with LTO): its
// call is what a layer pays to invoke a kernel. volatile: arguments the compiler cannot know.
static volatile uint16_t scalar;
static void *volatile pointer;
__attribute__((noinline, noclone, used, externally_visible))
void bench_kernel(uint8_t *pIn, uint8_t *pIm2ColBuffer, int8_t *pBias, uint8_t *pOut, int8_t *pWeight,
                  int32_t *pKappa, int32_t *pLambda, uint16_t out_mul, uint16_t out_shift, uint16_t dim_in_x,
                  uint16_t dim_in_y, uint16_t ch_in, uint16_t dim_out_x, uint16_t dim_out_y, uint16_t ch_out,
                  uint16_t dim_kernel_x, uint16_t dim_kernel_y, uint16_t padding_y_top, uint16_t padding_y_bottom,
                  uint16_t padding_x_left, uint16_t padding_x_right, uint16_t stride_x, uint16_t stride_y,
                  uint8_t flag_relu, uint8_t flag_batchnorm)
{
  asm volatile("" : : : "memory");
}

static void barriers(void *arg)
{
  for (int i = 0; i < BARRIERS; i++)
    pi_cl_team_barrier(0);
}

static void start(void)
{
  pi_perf_conf(1 << PI_PERF_CYCLES);
  pi_perf_reset();
  pi_perf_stop();
  pi_perf_start();
}

static int stop(void)
{
  pi_perf_stop();
  return pi_perf_read(PI_PERF_CYCLES);
}

// one 1D transfer between L2 and L1 (dir 1: L2 -> L1, 0: L1 -> L2), from its issue to the end of its wait
static int dma(void *l2, void *l1, int bytes, int dir)
{
  DMA_copy copy = {.ext = l2, .loc = l1, .number_of_2d_copies = 1, .number_of_1d_copies = 1,
                   .length_1d_copy = bytes, .dir = dir, .tid = dory_dma_allocate()};
  start();
  dory_dma_memcpy_async(&copy);
  dory_dma_barrier(&copy);
  int c = stop();
  dory_dma_free(&copy);
  return c;
}

// a 3D request as a layer issues it: every core pushes its share of the 2D copies (dory_dma_memcpy_3d_async), then
// waits; core 0 times it to the team barrier after the slowest core's wait (the barrier's cost is subtracted later)
#define ROWS 4
#define ROW_BYTES 16
#define ROW_STRIDE 32               // strided rows and copies: neither 1D nor 2D, DORY's 3D kind
static const int copies[] = {8, 16, 32, 64, 128};
#define N_COPIES (sizeof(copies) / sizeof(copies[0]))
static int cycles_3d[N_COPIES][REPS];
typedef struct { buffers_t *b; int copies; int cycles; } request_3d_t;

static void dma_3d(void *arg)
{
  request_3d_t *r = arg;
  DMA_copy copy = {.ext = r->b->l2, .loc = r->b->l1, .number_of_2d_copies = r->copies, .number_of_1d_copies = ROWS,
                   .length_1d_copy = ROW_BYTES, .stride_1d = ROW_STRIDE, .stride_2d = ROWS * ROW_STRIDE, .dir = 1,
                   .tid = dory_dma_allocate()};
  pi_cl_team_barrier(0);
  if (pi_core_id() == 0)
    start();
  dory_dma_memcpy_async(&copy);
  dory_dma_barrier(&copy);
  pi_cl_team_barrier(0);
  if (pi_core_id() == 0)
    r->cycles = stop();
  dory_dma_free(&copy);
}

// the issue of one 1D request (dory_dma_memcpy_async), then a wait (dory_dma_barrier) on it once it is complete
static void request(void *l2, void *l1, int dir, int *issue, int *wait)
{
  DMA_copy copy = {.ext = l2, .loc = l1, .number_of_2d_copies = 1, .number_of_1d_copies = 1,
                   .length_1d_copy = 16, .dir = dir, .tid = dory_dma_allocate()};
  start();
  dory_dma_memcpy_async(&copy);
  *issue = stop();
  dory_dma_barrier(&copy);
  start();
  dory_dma_barrier(&copy);
  *wait = stop();
  dory_dma_free(&copy);
}

static void bench(void *arg)
{
  buffers_t *b = arg;
  for (int r = 0; r < REPS; r++)
  {
    start();
    void *l1 = pmsis_l1_malloc(LAYER_L1_BYTES);
    pi_cl_team_fork(NUM_CORES, empty, 0);
    pmsis_l1_malloc_free(l1, LAYER_L1_BYTES);
    control[DISPATCH][r] = stop();
    start();
    pi_cl_team_fork(NUM_CORES, empty, 0);
    control[FORK][r] = stop();
    start();
    pi_cl_team_fork(NUM_CORES, barriers, 0);
    control[FORK_BARRIERS][r] = stop();
    DMA_copy copy;
    start();
    copy.tid = dory_dma_allocate();
    control[DMA_ALLOCATE][r] = stop();
    start();
    dory_dma_free(&copy);
    control[DMA_FREE][r] = stop();
    start();
    control[TIMER][r] = stop();
    uint16_t s = scalar;
    void *p = pointer;
    start();
    bench_kernel(p, p, p, p, p, p, p, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s);
    control[KERNEL_CALL][r] = stop();
    request(b->l2, b->l1, 1, &control[ISSUE_IN][r], &control[WAIT_IN][r]);
    request(b->l2, b->l1, 0, &control[ISSUE_OUT][r], &control[WAIT_OUT][r]);
    for (int k = 0; k < N_COPIES; k++)
    {
      request_3d_t request_3d = {.b = b, .copies = copies[k]};
      pi_cl_team_fork(NUM_CORES, dma_3d, &request_3d);
      cycles_3d[k][r] = request_3d.cycles;
    }
  }
  for (int s = 0; s < N_SIZES; s++)
    for (int r = 0; r < REPS; r++)
    {
      cycles[L2_L1][s][r] = dma(b->l2, b->l1, sizes[s], 1);
      cycles[L1_L2][s][r] = dma(b->l2, b->l1, sizes[s], 0);
#ifdef BENCH_L3
      start();
      cl_ram_read(b->l2, b->l3, sizes[s]);
      cycles[L3_L2][s][r] = stop();
      start();
      cl_ram_write(b->l3, b->l2, sizes[s]);
      cycles[L2_L3][s][r] = stop();
#endif
    }
}

#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
#define ZCU102_BOOTROM_ENTRY 0x1A000080        // as DORY's main.c: back to the UART boot ROM after the run
#define ZCU102_UART_TX_CFG   0x1A102098
#define ZCU102_UART_STATUS   0x1A1020A0
static void return_to_bootrom(void)
{
  while (*(volatile uint32_t *)ZCU102_UART_TX_CFG & (3 << 4))
    ;
  for (int idle = 0; idle < 32;)
    idle = (*(volatile uint32_t *)ZCU102_UART_STATUS & 1) ? 0 : idle + 1;
  __asm__ volatile("csrci mstatus, 8\n\tfence\n\tjr %0" : : "r"(ZCU102_BOOTROM_ENTRY) : "memory");
  __builtin_unreachable();
}
#endif

static void application(void *arg)
{
  buffers_t b = {0};
#ifdef BENCH_L3
  mem_init();
  b.l3 = ram_malloc(MAX_BYTES);
#endif
  b.l2 = pi_l2_malloc(MAX_BYTES);
  struct pi_device cluster_dev = {0};
  struct pi_cluster_conf conf;
  struct pi_cluster_task task = {0};
  pi_cluster_conf_init(&conf);
  conf.id = 0;
  pi_open_from_conf(&cluster_dev, &conf);
#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
  {   // as DORY's network.c: reset the cluster before opening it
    volatile uint32_t *cluster_ctrl = (volatile uint32_t *)(ARCHI_APB_SOC_CTRL_ADDR + 0x70);
    uint32_t ctrl = *cluster_ctrl;
    *cluster_ctrl = ctrl & ~(1u << 3);
    for (volatile int i = 0; i < 32; i++)
      ;
    *cluster_ctrl = ctrl | (1u << 3);
    for (volatile int i = 0; i < 32; i++)
      ;
  }
#endif
  if (pi_cluster_open(&cluster_dev) || b.l2 == NULL)
  {
    printf("ERROR: bench setup\n");
    pmsis_exit(-1);
  }
  b.l1 = pi_cl_l1_malloc(&cluster_dev, MAX_BYTES);
  pi_cluster_task(&task, bench, &b);
  task.nb_cores = NUM_CORES;      // the links are measured from core 0 alone; fork and barriers need them all
  pi_cluster_send_task_to_cl(&cluster_dev, &task);
  pi_cluster_close(&cluster_dev);
#ifdef BENCH_L3
  int links = N_LINKS;
#else
  int links = L3_L2;
#endif
  for (int l = 0; l < links; l++)
    for (int s = 0; s < N_SIZES; s++)
      for (int r = 0; r < REPS; r++)
        printf("BENCH,%s,%d,%d\n", names[l], sizes[s], cycles[l][s][r]);
  for (int c = 0; c < N_CONTROL; c++)
    for (int r = 0; r < REPS; r++)
      printf("CONTROL,%s,%d\n", control_names[c], control[c][r]);
  for (int k = 0; k < N_COPIES; k++)
    for (int r = 0; r < REPS; r++)
      printf("REQUEST3D,%d,%d,%d,%d\n", copies[k], ROWS, ROW_BYTES, cycles_3d[k][r]);
  printf("DORY: end of run\n");
#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
  return_to_bootrom();
#endif
}

int main()
{
  pi_time_wait_us(10000);
  pi_freq_set(PI_FREQ_DOMAIN_FC, 100000000);       // as DORY's main.c
  pi_time_wait_us(10000);
  pi_freq_set(PI_FREQ_DOMAIN_CL, 100000000);
  pi_time_wait_us(10000);
  pmsis_kickoff((void *)application);
  return 0;
}



#include "pmsis.h"
#include "pulp_nn_utils.h"


void pulp_nn_linear_lut_u8_i32_i8(
                  uint8_t *pIn,
                  int8_t *pBias,
                  int8_t *pOut,
                  int8_t *pWeight,
                  int8_t *pLUT,
                  uint16_t dim_vec,
                  uint16_t num_o_neurons)
{
    uint16_t dim_vec_in = dim_vec;
    uint16_t dim_vec_wt = dim_vec;

    int core_id = pi_core_id();
    int Log2Core = log2(NUM_CORES);
    int chunk = (num_o_neurons >> Log2Core) + ((num_o_neurons & (NUM_CORES-1))!=0);
    int start = min(chunk * core_id, num_o_neurons);
    int stop = min(start + chunk, num_o_neurons);

    v4u vecA;
    v4s vecB;
    v4s vecB2;

    int32_t *pOutBuffer = (int32_t *) pOut + start;

    int lft_neurons = (stop - start) & 0x01;    // this core's count: the last core can own fewer than chunk
    int stop_even = stop - lft_neurons;
    int i;

    for(i = start; i < stop_even; i += 2)
    {
        int sum = 0;
        int sum2 = 0;
        if (pBias != NULL)
        {
          sum = *(int32_t *)(pBias + 4*i);
          sum2 = *(int32_t *)(pBias + 4*i + 4);
        }

        uint8_t *pA = pIn;
        int8_t *pB = pWeight + (i * dim_vec_wt);
        int8_t *pB2 = pB + dim_vec_wt;

        for (int j = 0; j < (dim_vec >> 2); j++)
        {
            vecA = *((v4u*)pA);
            vecB = *((v4s*)pB);
            vecB2 = *((v4s*)pB2);
            sum = pulp_nn_look_up_u8_i32_i8(pLUT, vecA, vecB, sum);
            sum2 = pulp_nn_look_up_u8_i32_i8(pLUT, vecA, vecB2, sum2);
            pA+=4;
            pB+=4;
            pB2+=4;
        }

        uint16_t col_cnt = dim_vec & 0x3;
        while (col_cnt)
        {
            uint8_t inA = *pA;
            pA++;
            int8_t inB = *pB;
            pB++;
            int8_t inB5 = *pB2;
            pB2++;
            sum += inA * inB;
            sum2 += inA * inB5;
            col_cnt--;
        }

        *pOutBuffer = sum;
        pOutBuffer++;
        *pOutBuffer = sum2;
        pOutBuffer++;
    }
    if (lft_neurons && (stop - start) > 0)
    {
        int sum = 0;
        if (pBias != NULL)
        {
          sum = *(int32_t *)(pBias + 4*i);
        }

        uint8_t *pA = pIn;
        int8_t *pB = pWeight + (i * dim_vec_wt);

        for (int j = 0; j < (dim_vec >> 2); j++)
        {
            vecA = *((v4u*)pA);
            vecB = *((v4s*)pB);
            sum = pulp_nn_look_up_u8_i32_i8(pLUT, vecA, vecB, sum);
            pA+=4;
            pB+=4;
        }
        uint16_t col_cnt = dim_vec & 0x3;

        while (col_cnt)
        {
            uint8_t inA = *pA;
            pA++;
            int8_t inB = *pB;
            pB++;
            sum += inA * inB;
            col_cnt--;
        }

        *pOutBuffer = sum;
        pOutBuffer++;
    }
    
    pi_cl_team_barrier(0);
}

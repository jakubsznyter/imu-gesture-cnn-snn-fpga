/* pipeline.c - see pipeline.h */
#include "pipeline.h"
#include "imu_filters.h"

void filter_fragment(const int16_t raw[FRAG_LEN][N_CH], int16_t out[FRAG_LEN][N_CH], int mode)
{
    for (int c = 0; c < N_CH; c++) {
        fir_state_t fs; iir_state_t is;
        fir_init(&fs, raw[0][c]);  iir_init(&is, raw[0][c]);     /* start from the first sample */
        for (int t = 0; t < FRAG_LEN; t++)
            out[t][c] = mode == FILT_FIR ? fir_step(&fs, raw[t][c])
                      : mode == FILT_IIR ? iir_step(&is, raw[t][c])
                      : raw[t][c];
    }
}

/* (x - MEAN) * ISTD, rounding half to even (like np.round / AP_RND_CONV) + saturation */
static int16_t norm_one(int32_t x, int c)
{
    int64_t p = (int64_t)(x - NORM_MEAN[c]) * NORM_ISTD[c];      /* Q24 */
    int64_t q = p >> NORM_SHIFT;                                  /* floor */
    int64_t r = p - (q << NORM_SHIFT);                            /* remainder 0 .. 2^13-1 */
    int64_t half = (int64_t)1 << (NORM_SHIFT - 1);
    if (r > half || (r == half && (q & 1))) q++;
    if (q > 32767) q = 32767;
    if (q < -32768) q = -32768;
    return (int16_t)q;
}

void normalize_fragment(int16_t x[FRAG_LEN][N_CH])
{
    for (int t = 0; t < FRAG_LEN; t++)
        for (int c = 0; c < N_CH; c++)
            x[t][c] = norm_one(x[t][c], c);
}

void make_window(const int16_t xn[FRAG_LEN][N_CH], int w, int16_t win[N_CH * WIN_LEN])
{
    for (int c = 0; c < N_CH; c++)
        for (int t = 0; t < WIN_LEN; t++)
            win[c * WIN_LEN + t] = xn[w * WIN_STEP + t][c];
}

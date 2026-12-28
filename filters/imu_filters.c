/* imu_filters.c - see imu_filters.h */
#include "imu_filters.h"

/* round to nearest and shift right by sh bits, then limit to int16 */
static inline int16_t round_sat16(int32_t acc, int sh)
{
    int32_t v = (acc + (1 << (sh - 1))) >> sh;   /* arithmetic shift (gcc, HLS) */
    if (v >  32767) v =  32767;
    if (v < -32768) v = -32768;
    return (int16_t)v;
}

/* ---------------------------------------------------------------- FIR ---- */
void fir_init(fir_state_t *s, int16_t first)
{
    for (int k = 0; k < FIR_TAPS; k++)
        s->hist[k] = first;
}

int16_t fir_step(fir_state_t *s, int16_t x)
{
    /* shift the delay line: hist[0] = newest sample */
    for (int k = FIR_TAPS - 1; k > 0; k--)
        s->hist[k] = s->hist[k - 1];
    s->hist[0] = x;

    /* y = sum b_k * x[n-k]   (Q0 * Q1.15 -> Q.15, fits in 32 bit: max 2^30.4) */
    int32_t acc = 0;
    for (int k = 0; k < FIR_TAPS; k++)
        acc += (int32_t)FIR_COEF[k] * s->hist[k];
    return round_sat16(acc, FIR_FRAC);
}

/* ---------------------------------------------------------------- IIR ---- */
void iir_init(iir_state_t *s, int16_t first)
{
    /* every section has DC gain 1, so in steady state x = y = first */
    for (int i = 0; i < IIR_SECTIONS; i++)
        s->x1[i] = s->x2[i] = s->y1[i] = s->y2[i] = first;
}

int16_t iir_step(iir_state_t *s, int16_t x)
{
    int16_t v = x;
    for (int i = 0; i < IIR_SECTIONS; i++) {           /* biquads in series */
        const int16_t *c = IIR_COEF[i];                 /* b0 b1 b2 a1 a2 (Q2.14) */
        int32_t acc = (int32_t)c[0] * v
                    + (int32_t)c[1] * s->x1[i]
                    + (int32_t)c[2] * s->x2[i]
                    - (int32_t)c[3] * s->y1[i]
                    - (int32_t)c[4] * s->y2[i];
        int16_t y = round_sat16(acc, IIR_FRAC);
        s->x2[i] = s->x1[i];  s->x1[i] = v;             /* update the state */
        s->y2[i] = s->y1[i];  s->y1[i] = y;
        v = y;                                          /* output -> next section */
    }
    return v;
}

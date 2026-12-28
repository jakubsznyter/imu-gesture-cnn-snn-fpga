/* imu_filters.h - fixed-point FIR / IIR low-pass filters for the IMU channels.
 * Same arithmetic as the bit-accurate model in design_filters.py.
 * Plain C (no malloc, no float) -> usable on the Cortex-A9 and in Vitis HLS. */
#ifndef IMU_FILTERS_H
#define IMU_FILTERS_H
#include <stdint.h>
#include "filter_coeffs.h"

#define IMU_CHANNELS 6          /* ax ay az gx gy gz */

/* state of one FIR channel: last FIR_TAPS input samples */
typedef struct { int16_t hist[FIR_TAPS]; } fir_state_t;

/* state of one IIR channel: x[n-1], x[n-2], y[n-1], y[n-2] of every biquad */
typedef struct { int16_t x1[IIR_SECTIONS], x2[IIR_SECTIONS], y1[IIR_SECTIONS], y2[IIR_SECTIONS]; } iir_state_t;

/* Start a new recording: fill the state with the first sample, so the
 * filter starts in steady state (no jump from 0 to 1 g on the accelerometer). */
void    fir_init(fir_state_t *s, int16_t first);
void    iir_init(iir_state_t *s, int16_t first);

/* one new input sample -> one filtered output sample */
int16_t fir_step(fir_state_t *s, int16_t x);
int16_t iir_step(iir_state_t *s, int16_t x);

#endif

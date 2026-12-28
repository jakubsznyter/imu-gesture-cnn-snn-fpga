// filt.h - PL preprocessing filter: one gesture fragment (364 samples x 6 channels) in DDR
// -> FIR / IIR / raw copy -> DDR. Same fixed-point arithmetic as filters/imu_filters.c
// (and the Python reference design_filters.py): bit-exact.
#pragma once
#include <stdint.h>

#define FRAG_LEN   364                    // 3.5 s at 104 Hz (0.4 s before the trigger + 3.1 s after)
#define N_CH       6                      // ax ay az gx gy gz
#define FRAG_WORDS (FRAG_LEN * N_CH)      // layout [t][c], like frag[][] in live_gesture.c

enum { FILT_RAW = 0, FILT_FIR = 1, FILT_IIR = 2 };

// raw / out: int16 fragments in DDR (m_axi, port HP0); mode: FILT_RAW / FILT_FIR / FILT_IIR.
// The filter state starts from the first sample of the fragment (steady state, no transient
// from 0) and is never carried over to the next fragment.
void filt_top(const int16_t raw[FRAG_WORDS], int16_t out[FRAG_WORDS], int mode);

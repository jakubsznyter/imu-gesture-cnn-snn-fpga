#pragma once
#include "formats.h"

#define N_IN  12   // spike channels: 6 axes x (up, down)
#define N_HID 64   // neurony LIF

// Accumulator of the potential update: the sum is EXACT,
// rounding happens only when it is stored in u1_t / u2_t.
typedef ap_fixed<48, 16> sacc_t;
// Reference level of the delta encoding (multiple of theta on the x_t grid).
typedef ap_fixed<18, 7> ref_t;

#define N_RES 8   // result format shared by CNN and SNN (DFX)
void snn_top(const x_t x[N_CH][T_WIN], int res[N_RES]);

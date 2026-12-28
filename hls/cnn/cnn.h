#pragma once
#include "formats.h"

// Accumulator of the convolutions and the linear layer: wide enough for the sum of products
// to be EXACT (no rounding); rounding happens only when a layer result is stored.
typedef ap_fixed<48, 16> cacc_t;

#define N_RES 8   // result format shared by CNN and SNN (DFX)
void cnn_top(const x_t x[N_CH][T_WIN], int res[N_RES]);

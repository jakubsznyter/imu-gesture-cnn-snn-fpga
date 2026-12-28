#include "cnn.h"
#include "cnn_weights.h"

// 1D convolution: kernel 5, padding 2 (zeros at the edges), output of the same length.
template <int CI, int CO, int L, typename TI, typename TO>
void conv(const TI in[CI][L], TO out[CO][L], const cnn_w_t w[CO][CI][5], const cnn_w_t b[CO]) {
    for (int o = 0; o < CO; o++)
        for (int t = 0; t < L; t++) {
            cacc_t s = b[o];
            for (int i = 0; i < CI; i++)
                for (int k = 0; k < 5; k++) {
                    int tt = t + k - 2;
                    if (tt >= 0 && tt < L) s += w[o][i][k] * in[i][tt];
                }
            out[o][t] = s;                     // rounding (AP_RND_CONV) + saturation to TO
        }
}

// ReLU + MaxPool 2: the larger of every pair, negative -> 0. An odd last element is dropped.
template <int C, int L, typename T>
void relu_pool(const T in[C][L], T out[C][L / 2]) {
    for (int c = 0; c < C; c++)
        for (int t = 0; t < L / 2; t++) {
            T m = in[c][2 * t] > in[c][2 * t + 1] ? in[c][2 * t] : in[c][2 * t + 1];
            out[c][t] = m > 0 ? m : T(0);
        }
}

void cnn_top(const x_t x[N_CH][T_WIN], int res[N_RES]) {
    // Interfaces: the CPU gives the DDR address of the window (m_axi); start/done and the 5 logits go over AXI-Lite.
#pragma HLS INTERFACE mode=m_axi port=x offset=slave bundle=gmem depth=2028
#pragma HLS INTERFACE mode=s_axilite port=res
#pragma HLS INTERFACE mode=s_axilite port=return

    // Copy of the window in local memory (BRAM): the convolution reads every sample many times,
    // so DDR is read once, sequentially (burst), instead of every time over AXI.
    static x_t xb[N_CH][T_WIN];
    for (int c = 0; c < N_CH; c++)
        for (int t = 0; t < T_WIN; t++) xb[c][t] = x[c][t];

    static c1_t a1[16][L1];  static c1_t p1[16][L2];
    static c2_t a2[32][L2];  static c2_t p2[32][L3];
    static c3_t a3[32][L3];
    gap_t g[32];

    conv<N_CH, 16, L1>(xb, a1, C1_W, C1_B);   relu_pool<16, L1>(a1, p1);
    conv<16, 32, L2>(p1, a2, C2_W, C2_B);    relu_pool<32, L2>(a2, p2);
    conv<32, 32, L3>(p2, a3, C3_W, C3_B);

    // ReLU + mean over time = sum x (1/84)
    for (int c = 0; c < 32; c++) {
        ap_fixed<32, 18> s = 0;                // sum of 84 c3_t values - exact
        for (int t = 0; t < L3; t++)
            if (a3[c][t] > 0) s += a3[c][t];
        g[c] = s * RECIP_L3;                   // rounding to gap_t
    }
    // linear layer 32 -> 5
    logit_t out[N_CLS];
    for (int o = 0; o < N_CLS; o++) {
        cacc_t s = FC_B[o];
        for (int c = 0; c < 32; c++) s += FC_W[o][c] * g[c];
        out[o] = s;                            // rounding to logit_t
    }
    // result in the format shared with the SNN: raw logit bits (x 2^8), spikes = 0, class
    int cls = 0;
    logit_t best = out[0];                     // best value so far in a register, not in an array
    for (int o = 0; o < N_CLS; o++) {
        res[o] = (out[o] * 256).to_int();
        if (out[o] > best) { best = out[o]; cls = o; }
    }
    res[5] = 0; res[6] = 0; res[7] = cls;
}

#include "snn.h"
#include "snn_weights.h"

void snn_top(const x_t x_in[N_CH][T_WIN], int res[N_RES]) {
    // Interfaces: identical to cnn_top (required by DFX).
#pragma HLS INTERFACE mode=m_axi port=x_in offset=slave bundle=gmem depth=2028
#pragma HLS INTERFACE mode=s_axilite port=res
#pragma HLS INTERFACE mode=s_axilite port=return

    // Copy of the window in local memory (BRAM), as in the CNN: DDR is read once, in bursts.
    static x_t x[N_CH][T_WIN];
    for (int c = 0; c < N_CH; c++)
        for (int t = 0; t < T_WIN; t++) x[c][t] = x_in[c][t];

    ref_t ref[N_CH];                     // delta encoding: reference level of every axis
    u1_t u1[N_HID]; bool s1[N_HID];      // potentials and spikes of the hidden neurons
    u2_t u2[N_CLS]; acc_t acc[N_CLS];    // output potentials and their sum over time
    int cnt_in = 0, cnt_hid = 0;

    for (int c = 0; c < N_CH; c++) ref[c] = x[c][0];          // start from the first sample
    for (int j = 0; j < N_HID; j++) { u1[j] = 0; s1[j] = false; }
    for (int k = 0; k < N_CLS; k++) { u2[k] = 0; acc[k] = 0; }

    for (int t = 0; t < T_WIN; t++) {
        // 1) delta encoding: spike when the signal moves away from the level by >= THETA
        bool s_in[N_IN];
        for (int c = 0; c < N_CH; c++) {
            bool up = false, dn = false;
            if (t > 0) {
                ref_t d = x[c][t] - ref[c];
                up = d >= THETA;
                dn = d <= -THETA;
                if (up) ref[c] += THETA;
                if (dn) ref[c] -= THETA;
            }
            s_in[c] = up; s_in[c + N_CH] = dn;
            cnt_in += up + dn;
        }
        // 2) hidden LIF neurons: leak + weights of the active inputs + bias - reset
        bool s1_new[N_HID];
        for (int j = 0; j < N_HID; j++) {
            sacc_t s = BETA * u1[j] + B1[j];
            for (int i = 0; i < N_IN; i++)
                if (s_in[i]) s += W1[j][i];          // spike = 1, so no multiplication
            if (s1[j]) s -= THR;                      // reset by subtracting the threshold
            u1[j] = s;                                // rounding + saturation to u1_t
            s1_new[j] = u1[j] > THR;
            cnt_hid += s1_new[j];
        }
        for (int j = 0; j < N_HID; j++) s1[j] = s1_new[j];
        // 3) outputs: leaky integrators + sum over time
        for (int k = 0; k < N_CLS; k++) {
            sacc_t s = BETA * u2[k] + B2[k];
            for (int j = 0; j < N_HID; j++)
                if (s1[j]) s += W2[k][j];
            u2[k] = s;
            acc[k] = acc[k] + u2[k];
        }
    }
    // result in the format shared with the CNN: raw bits of the sums (x 2^18), spike counts, class
    int cls = 0;
    acc_t best = acc[0];                       // best value so far in a register, not in an array
    for (int k = 0; k < N_CLS; k++) {
        res[k] = (acc[k] * 262144).to_int();
        if (acc[k] > best) { best = acc[k]; cls = k; }
    }
    res[5] = cnt_in; res[6] = cnt_hid; res[7] = cls;
}

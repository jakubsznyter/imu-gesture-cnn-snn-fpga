/* pipeline.h - gesture preprocessing on the CPU (PS), bit-exact with Python:
 *   fragment of 364 raw samples -> filter (raw / FIR / IIR, state starts from the first sample)
 *   -> normalisation (x - MEAN) * ISTD to the input format of the accelerators (ap_fixed<16,5>)
 *   -> 3 windows of 338 samples (offsets 0, 13, 26), layout [channel][time]. */
#ifndef PIPELINE_H
#define PIPELINE_H
#include <stdint.h>

#define N_CH      6
#define FRAG_LEN  364          /* 3.5 s: 0.4 s before the trigger + 3.1 s after */
#define PRE_LEN   42           /* 0.4 s before the trigger */
#define WIN_LEN   338          /* model window, 3.25 s */
#define WIN_STEP  13           /* window stride, 125 ms */
#define N_WIN     3            /* (364 - 338) / 13 + 1 */

enum { FILT_RAW = 0, FILT_FIR = 1, FILT_IIR = 2 };

/* normalisation from models/export_hls.py (norm.h): mean in LSB, 1/std in Q24 */
static const int32_t NORM_MEAN[N_CH] = {247, 7567, -2187, 39, 80, -15};
static const int32_t NORM_ISTD[N_CH] = {17918, 22149, 16679, 11107, 8795, 14574};
#define NORM_SHIFT 13          /* Q24 -> Q11 (11 fractional bits in ap_fixed<16,5>) */

void filter_fragment(const int16_t raw[FRAG_LEN][N_CH], int16_t out[FRAG_LEN][N_CH], int mode);
void normalize_fragment(int16_t x[FRAG_LEN][N_CH]);                 /* in place */
void make_window(const int16_t xn[FRAG_LEN][N_CH], int w, int16_t win[N_CH * WIN_LEN]);

#endif

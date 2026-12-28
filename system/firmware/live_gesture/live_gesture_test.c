/******************************************************************************
 * live_gesture_test.c - live_gesture.c with the complete prompted test on the board (no PC script).
 * Checked in simulation; the results in live_results were recorded with live_gesture.c and scripts/live_eval.py.
 *
 *   IMU (104 Hz, PL logic) -> motion trigger -> 3.5 s fragment
 *   -> FIR filter in the PL (filt_top; if it does not answer: the same filter on the ARM) + normalisation + 3 windows (CPU)
 *   -> CNN and SNN accelerators (PL, through DDR / port HP0) -> result on the UART
 *
 * Trigger as in the dataset recording (record_auto.py): start when |w| > 15 deg/s
 * for 3 consecutive samples; the fragment starts 0.4 s earlier (ring buffer).
 * The next gesture is possible after 0.5 s of rest (|w| < 8 deg/s).
 *
 * Decision for a gesture = sum of the network outputs over the 3 windows (N_WIN_USED = 3, as in the
 * offline evaluation); N_WIN_USED = 1 uses window 0 only.
 * UART output, one line per model:
 *   G,<gesture nr>,<time since start [ms]>,<model>,<filter>,<CLASS>,<inference time [us]>
 * Lines starting with '#' are comments / timing measurements.
 * At the trigger moment: "# trigger,<gesture nr>,<time since start [ms]>" (the result comes 3.1 s later).
 * Key 't' in the terminal: print the raw / FIR / IIR traces of the next gesture (lines T,...).
 * Prompted test on the board: 'e' = both networks, '1' / '2' = CNN / SNN only.
 *   10 repetitions of each class in random order; the next prompt comes after 0.5 s of rest.
 *   No trigger within 15 s (8 s for IDLE) is counted as NONE; NONE is correct only for IDLE.
 *   After every prompt "E,<k>,<target>,<CNN class>,<SNN class>"; at the end accuracy, confusion matrix,
 *   precision, recall, mean computation time and mean response time.
 *   'i' = idle test: 60 s without gestures, counts false triggers.
 ******************************************************************************/
#include <stdint.h>
#include <string.h>
#include "platform.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xparameters.h"
#include "xiltimer.h"
#include "sleep.h"
#include "xuartps_hw.h"
#include "pipeline.h"
#include "imu_filters.h"

/* windows classified per gesture: 1 = window 0 only, 3 = sum of 3 windows (deployed) */
#define N_WIN_USED 3

#ifndef STDIN_BASEADDRESS
#define STDIN_BASEADDRESS 0xE0000000u   /* UART0 on the PYNQ-Z2 */
#endif

/* ----------------------------------------------------------- addresses ---- */
#define BRAM_BASE   0x40000000u    /* IMU: mailbox in BRAM */
#define CNN_BASE    0x40010000u    /* Address Editor in Vivado */
#define SNN_BASE    0x40020000u
#define FILT_BASE   0x40030000u    /* PL filter filt_top (hls/filt) */
#define FILT_RAW_LO 0x10           /* filt_top registers (xfilt_top_hw.h) */
#define FILT_RAW_HI 0x14
#define FILT_OUT_LO 0x1C
#define FILT_OUT_HI 0x20
#define FILT_MODE   0x28
#define REG_REQUEST 0x00
#define REG_STATUS  0x08
#define REG_WHOAMI  0x0C
#define REG_AXES    0x10
#define STATUS_DONE 0x80000000u
#define ACC_CTRL    0x00           /* accelerators: bit0 start, bit1 done, bit4 continue */
#define ACC_X_LO    0x10
#define ACC_X_HI    0x14
#define ACC_RES     0x20

/* ------------------------------------------------------- parameters ---- */
#define SAMPLE_RATE_HZ 104u
#define GYR_LSB_PER_DPS 114.2857   /* 1 / 8.75 mdps */
#define START_DPS   15.0
#define START_COUNT 3
#define QUIET_DPS   8.0
#define QUIET_SAMPLES 52           /* 0.5 s */
#define FILTER_MODE FILT_FIR       /* the deployed filter */

static const char *CLS[5] = {"CIRCLE", "SQUARE", "TRIANGLE", "STROKE", "IDLE"};
static const char *FILT_NAME[3] = {"RAW", "FIR", "IIR"};

static const uint64_t TIMER_HZ = COUNTS_PER_SECOND;
#define PERIOD_TICKS  ((XTime)(TIMER_HZ / SAMPLE_RATE_HZ))
#define TIMEOUT_TICKS ((XTime)(TIMER_HZ / 1000u))

static inline XTime now(void) { XTime t; XTime_GetTime(&t); return t; }
static inline uint32_t us(XTime t) { return (uint32_t)((t * 1000000ull) / TIMER_HZ); }

/* ------------------------------------------------------------- IMU ---- */
static void reset_fpga_logic(void)
{
    Xil_Out32(0xF8000008, 0xDF0D);  Xil_Out32(0xF8000240, 0x0F);   /* reset PL */
    usleep(10000);
    Xil_Out32(0xF8000240, 0x00);    Xil_Out32(0xF8000004, 0x767B);
    usleep(200000);                                                 /* sensor configuration */
}

static int measure(int16_t axes[N_CH])
{
    Xil_Out32(BRAM_BASE + REG_STATUS, 0);
    Xil_Out32(BRAM_BASE + REG_REQUEST, 1);
    XTime t0 = now();
    while ((Xil_In32(BRAM_BASE + REG_STATUS) & STATUS_DONE) == 0)
        if (now() - t0 > TIMEOUT_TICKS) { Xil_Out32(BRAM_BASE + REG_REQUEST, 0); return -1; }
    Xil_Out32(BRAM_BASE + REG_REQUEST, 0);
    for (int i = 0; i < N_CH; i++) axes[i] = (int16_t)Xil_In32(BRAM_BASE + REG_AXES + 4u * i);
    return 0;
}

static void dump_bram(void)              /* diagnostics: raw mailbox words 0x00..0x24 */
{
    xil_printf("# BRAM:");
    for (uint32_t off = 0; off <= 0x24; off += 4)
        xil_printf(" %02x=%08x", off, Xil_In32(BRAM_BASE + off));
    xil_printf("\r\n");
}

/* ---------------------------------------------------- accelerators ---- */
static int16_t win[N_CH * WIN_LEN] __attribute__((aligned(64)));   /* window buffer in DDR */

static XTime run_accel(uint32_t base, int32_t res[8])
{
    Xil_Out32(base + ACC_X_LO, (uint32_t)(UINTPTR)win);
    Xil_Out32(base + ACC_X_HI, 0);
    XTime t0 = now();
    Xil_Out32(base + ACC_CTRL, 0x01);
    while ((Xil_In32(base + ACC_CTRL) & 0x02) == 0) { }
    XTime t1 = now();
    for (int k = 0; k < 8; k++) res[k] = (int32_t)Xil_In32(base + ACC_RES + 4 * k);
    Xil_Out32(base + ACC_CTRL, 0x10);
    return t1 - t0;
}

/* ------------------------------------------------- evaluation mode ---- */
#define EVAL_REPS   10                   /* repetitions per class in the prompted test */
#define EVAL_N      (5 * EVAL_REPS)
#define WAIT_GESTURE_S 15                /* no trigger within this time after the prompt -> NONE */
#define WAIT_IDLE_S     8
#define NONE        5                    /* extra column of the confusion matrix: no trigger */
#define IDLE_TEST_S 60                   /* length of the idle test [s] */
#define EVAL_ORDER  0    /* prompt order: 0 = random, 1 = the 5 classes in turn (showcase), 2 = 10 of each class in a row */

static int eval_on = 0, eval_k = 0, eval_prompted = 0;
static int eval_model = 2;                 /* 0 = CNN only, 1 = SNN only, 2 = both */
static const char *MODEL_NAME[3] = {"CNN", "SNN", "CNN + SNN"};
static uint8_t eval_seq[EVAL_N];         /* prompted classes in random order */
static uint16_t conf[2][5][6];           /* [model][true class][predicted class or NONE] */
static uint64_t eval_comp_us = 0, eval_resp_ms = 0;
static uint32_t eval_trig = 0;           /* prompts with a trigger */
static XTime eval_t_prompt = 0;
static uint32_t rng_state = 1;

static uint32_t rnd(void)                /* xorshift32 */
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return rng_state;
}

static void eval_start(XTime seed, int model)
{
    eval_model = model;
    rng_state = (uint32_t)seed | 1u;
    for (int i = 0; i < EVAL_N; i++)
        eval_seq[i] = (EVAL_ORDER == 2) ? (uint8_t)(i / EVAL_REPS)   /* 10x CIRCLE, 10x SQUARE, ... */
                                        : (uint8_t)(i % 5);          /* CIRCLE, SQUARE, TRIANGLE, STROKE, IDLE, ... */
    if (EVAL_ORDER == 0)
        for (int i = EVAL_N - 1; i > 0; i--) {             /* Fisher-Yates shuffle */
            int j = (int)(rnd() % (uint32_t)(i + 1));
            uint8_t t = eval_seq[i]; eval_seq[i] = eval_seq[j]; eval_seq[j] = t;
        }
    memset(conf, 0, sizeof(conf));
    eval_k = 0; eval_prompted = 0; eval_comp_us = 0; eval_resp_ms = 0; eval_trig = 0; eval_on = 1;
    xil_printf("# EVAL start (%s): %d gestures (%d per class, %s)\r\n", MODEL_NAME[eval_model], EVAL_N, EVAL_REPS,
               EVAL_ORDER == 0 ? "random order" : EVAL_ORDER == 1 ? "classes in turn" : "classes in blocks");
}

static void eval_prompt(void)
{
    int c = eval_seq[eval_k];
    xil_printf("# EVAL %d/%d: draw %s%s\r\n", eval_k + 1, EVAL_N, CLS[c],
               c == 4 ? " (no gesture, small hand movement as when recording)" : "");
    eval_prompted = 1; eval_t_prompt = now();
}

static void print_pct(const char *name, uint32_t num, uint32_t den)   /* "name xx.x %" without floats */
{
    uint32_t p = den ? (1000u * num + den / 2) / den : 0;
    xil_printf(" %s %u.%u%%", name, p / 10, p % 10);
}

static void eval_summary(void)
{
    xil_printf("# EVAL done (%s): %d gestures, mean computation %u us, mean response (trigger -> result) %u ms\r\n",
               MODEL_NAME[eval_model], EVAL_N, eval_trig ? (uint32_t)(eval_comp_us / eval_trig) : 0,
               eval_trig ? (uint32_t)(eval_resp_ms / eval_trig) : 0);
    for (int m = 0; m < 2; m++) {
        if (eval_model != 2 && m != eval_model) continue;
        uint32_t ok = 0;
        for (int c = 0; c < 5; c++) ok += conf[m][c][c];
        ok += conf[m][4][NONE];                      /* IDLE without a trigger is correct */
        xil_printf("# RESULT %s: %u/%d correct,", m == 0 ? "CNN" : "SNN", ok, EVAL_N);
        print_pct("accuracy", ok, EVAL_N);
        xil_printf("\r\n# confusion %s (rows = true, cols = predicted: CI SQ TR ST ID NONE)\r\n", m == 0 ? "CNN" : "SNN");
        for (int c = 0; c < 5; c++) {
            xil_printf("#   %-8s", CLS[c]);
            for (int p = 0; p < 6; p++) xil_printf(" %3u", conf[m][c][p]);
            uint32_t row = 0, col = 0;
            for (int p = 0; p < 6; p++) row += conf[m][c][p];
            for (int p = 0; p < 5; p++) col += conf[m][p][c];
            xil_printf("   ");
            print_pct("precision", conf[m][c][c], col);
            print_pct("recall", conf[m][c][c] + (c == 4 ? conf[m][c][NONE] : 0), row);
            xil_printf("\r\n");
        }
    }
}

/* ------------------------------------------------------------ gesture ---- */
/* Buffers shared with the PL filter (DDR, read/written by the PL through HP0 - not through the
 * CPU cache): 64-byte aligned and padded to whole cache lines (2184 -> 2208 int16 = 69 lines),
 * so flush / invalidate never touches other variables. */
#define FRAG_PAD 2208
static int16_t frag[FRAG_PAD / N_CH][N_CH] __attribute__((aligned(64)));   /* raw fragment 3.5 s (rows 0..363) */
static int16_t pl_fir[FRAG_PAD / N_CH][N_CH] __attribute__((aligned(64))); /* PL FIR output */
static int16_t xn[FRAG_LEN][N_CH];       /* after the filter and the normalisation */
static int pl_filter_ok = 1;             /* 0 after a PL timeout -> ARM filter is used */

/* PL filter: frag (already flushed to DDR) -> out. Returns the core time (start -> done) or
 * 0 on timeout (10 ms; normal run 0.07 / 0.18 ms). */
static XTime run_filt(int mode, int16_t (*out)[N_CH])
{
    Xil_DCacheInvalidateRange((UINTPTR)out, FRAG_PAD * 2);     /* no dirty line may overwrite PL data */
    Xil_Out32(FILT_BASE + FILT_RAW_LO, (uint32_t)(UINTPTR)frag);
    Xil_Out32(FILT_BASE + FILT_RAW_HI, 0);
    Xil_Out32(FILT_BASE + FILT_OUT_LO, (uint32_t)(UINTPTR)out);
    Xil_Out32(FILT_BASE + FILT_OUT_HI, 0);
    Xil_Out32(FILT_BASE + FILT_MODE, (uint32_t)mode);
    XTime t0 = now();
    Xil_Out32(FILT_BASE + ACC_CTRL, 0x01);
    while ((Xil_In32(FILT_BASE + ACC_CTRL) & 0x02) == 0)
        if (now() - t0 > 10 * TIMEOUT_TICKS) return 0;
    XTime t1 = now();
    Xil_Out32(FILT_BASE + ACC_CTRL, 0x10);
    Xil_DCacheInvalidateRange((UINTPTR)out, FRAG_PAD * 2);     /* read the fresh PL result */
    return t1 - t0;
}

static void print_trace(void)            /* raw / FIR / IIR traces for plotting (key 't') */
{
    /* FIR = the deployed output of the PL filter; IIR (not deployed) is computed on the ARM here,
     * only for the plot - same fixed-point arithmetic, bit-exact with the PL (C-sim / co-sim). */
    static int16_t fir_arm[FRAG_LEN][N_CH], iir_arm[FRAG_LEN][N_CH];
    const int16_t (*raw)[N_CH] = (const int16_t (*)[N_CH])frag;
    int16_t (*fir)[N_CH] = pl_fir, (*iir)[N_CH] = iir_arm;
    if (!pl_filter_ok) { filter_fragment(raw, fir_arm, FILT_FIR); fir = fir_arm; }
    filter_fragment(raw, iir_arm, FILT_IIR);
    xil_printf("# trace: T,i,raw ax ay az gx gy gz,FIR x6 (%s),IIR x6 (ARM)\r\n", pl_filter_ok ? "PL" : "ARM");
    for (int t = 0; t < FRAG_LEN; t++) {
        xil_printf("T,%d", t);
        for (int c = 0; c < N_CH; c++) xil_printf(",%d", frag[t][c]);
        for (int c = 0; c < N_CH; c++) xil_printf(",%d", fir[t][c]);
        for (int c = 0; c < N_CH; c++) xil_printf(",%d", iir[t][c]);
        xil_printf("\r\n");
    }
}

static XTime classify(int nr, XTime t_trig, XTime t_start, int pred[2], int only)   /* only: -1 = both, 0 = CNN, 1 = SNN */
{
    XTime t0 = now(), t_core = 0;
    if (pl_filter_ok) {                                         /* FIR in the PL */
        Xil_DCacheFlushRange((UINTPTR)frag, FRAG_PAD * 2);      /* raw fragment cache -> DDR */
        t_core = run_filt(FILTER_MODE, pl_fir);
        if (t_core == 0) {
            pl_filter_ok = 0;
            xil_printf("# ERROR: PL filter (0x%08x) does not answer - using the ARM filter\r\n", FILT_BASE);
        }
    }
    if (pl_filter_ok) memcpy(xn, pl_fir, sizeof(xn));
    else filter_fragment((const int16_t (*)[N_CH])frag, xn, FILTER_MODE);
    XTime t1 = now();
    normalize_fragment(xn);
    XTime t2 = now();

    int64_t sum[2][5] = {{0}};
    XTime t_inf[2] = {0, 0}, t_copy = 0;
    for (int w = 0; w < N_WIN_USED; w++) {
        XTime a = now();
        make_window(xn, w, win);
        Xil_DCacheFlushRange((UINTPTR)win, sizeof(win));       /* window: cache -> DDR */
        t_copy += now() - a;
        for (int m = 0; m < 2; m++) {
            if (only >= 0 && m != only) continue;
            int32_t res[8];
            t_inf[m] += run_accel(m == 0 ? CNN_BASE : SNN_BASE, res);
            for (int k = 0; k < 5; k++) sum[m][k] += res[k];
        }
    }
    XTime t3 = now();

    uint32_t t_ms = us(t_trig - t_start) / 1000;
    for (int m = 0; m < 2; m++) {
        pred[m] = -1;
        if (only >= 0 && m != only) continue;
        int best = 0;
        for (int k = 1; k < 5; k++) if (sum[m][k] > sum[m][best]) best = k;
        pred[m] = best;
        xil_printf("G,%d,%u,%s,%s,%s,%u\r\n", nr, t_ms, m == 0 ? "CNN" : "SNN",
                   FILT_NAME[FILTER_MODE], CLS[best], us(t_inf[m]));
    }
    xil_printf("# timing [us]: filter %u, normalize %u, windows+flush %u, CNN %u, SNN %u, total %u\r\n",
               us(t1 - t0), us(t2 - t1), us(t_copy), us(t_inf[0]), us(t_inf[1]), us(t3 - t0));
    return t3 - t0;
}

/* ------------------------------------------------------------ main ---- */
int main(void)
{
    init_platform();
    usleep(1000);                                   /* starts the xiltimer timer */
    xil_printf("\r\n# live_gesture_test: IMU %u Hz, filter %s in PL, models CNN + SNN on FPGA\r\n",
               SAMPLE_RATE_HZ, FILT_NAME[FILTER_MODE]);
    reset_fpga_logic();
    int16_t ax[N_CH];
    if (measure(ax) != 0) { xil_printf("# ERROR: IMU logic does not answer\r\n"); return 1; }
    xil_printf("# WHO_AM_I = 0x%02x (expected 0x6c)\r\n", Xil_In32(BRAM_BASE + REG_WHOAMI) & 0xFF);
    dump_bram();
    xil_printf("# first measure: %d %d %d %d %d %d\r\n", ax[0], ax[1], ax[2], ax[3], ax[4], ax[5]);
    xil_printf("# output: G,gesture_nr,time_ms,model,filter,class,inference_us (%d window%s)\r\n", N_WIN_USED, N_WIN_USED > 1 ? "s" : "");
    xil_printf("# draw a gesture (start/end at rest); keys: 't' = raw/FIR/IIR trace of next gesture, 'w' = live view, 's' = stats, '1' = evaluation CNN, '2' = evaluation SNN, 'e' = evaluation both (%d gestures), 'i' = idle test (%d s)\r\n", EVAL_N, IDLE_TEST_S);

    const int64_t start_thr = (int64_t)(START_DPS * GYR_LSB_PER_DPS) * (int64_t)(START_DPS * GYR_LSB_PER_DPS);
    const int64_t quiet_thr = (int64_t)(QUIET_DPS * GYR_LSB_PER_DPS) * (int64_t)(QUIET_DPS * GYR_LSB_PER_DPS);

    int16_t ring[PRE_LEN][N_CH]; int ring_pos = 0, ring_fill = 0;
    enum { WAIT, COLLECT, REST } state = WAIT;
    int above = 0, quiet = 0, n = 0, nr = 0, trace = 0, show = 0;
    uint32_t samples = 0, timeouts = 0, missed = 0;
    uint32_t frag_gaps = 0;                 /* missed slots + timeouts while collecting a fragment */
    XTime t_start = now(), next = t_start, t_trig = 0;
    XTime idle_end = 0; uint32_t idle_trig = 0;    /* idle test: end time (0 = off), false triggers */

    while (1) {
        /* key from the terminal (non-blocking) */
        if (XUartPs_IsReceiveData(STDIN_BASEADDRESS)) {
            char ch = XUartPs_ReadReg(STDIN_BASEADDRESS, XUARTPS_FIFO_OFFSET);
            if (ch == 't') { trace = 1; xil_printf("# trace on for next gesture\r\n"); }
            if (ch == 'w') { show = !show; xil_printf("# live view %s\r\n", show ? "on" : "off"); }
            if (ch == 'r') dump_bram();
            if (ch == 'e') eval_start(now(), 2);
            if (ch == '1') eval_start(now(), 0);
            if (ch == '2') eval_start(now(), 1);
            if (ch == 'i') {
                idle_end = now() + (XTime)IDLE_TEST_S * TIMER_HZ; idle_trig = 0;
                xil_printf("# IDLE TEST: no gestures for %d s\r\n", IDLE_TEST_S);
            }
            if (ch == 's') xil_printf("# stats: %u samples, %u timeouts, %u missed sample slots, %u gaps inside fragments, "
                                      "PL filter %s\r\n",
                                      samples, timeouts, missed, frag_gaps,
                                      pl_filter_ok ? "on" : "OFF");
        }
        if (idle_end && now() > idle_end) {
            xil_printf("# IDLE RESULT: %u false triggers in %d s\r\n", idle_trig, IDLE_TEST_S);
            idle_end = 0;
        }
        if (eval_on && !eval_prompted && state == WAIT && !idle_end) eval_prompt();
        if (eval_on && eval_prompted && !idle_end && state == WAIT && above == 0) {     /* prompt without a trigger */
            int tgt = eval_seq[eval_k];
            if (now() - eval_t_prompt > (XTime)(tgt == 4 ? WAIT_IDLE_S : WAIT_GESTURE_S) * TIMER_HZ) {
                for (int m = 0; m < 2; m++) if (eval_model == 2 || eval_model == m) conf[m][tgt][NONE]++;
                xil_printf("E,%d,%s,NONE\r\n", eval_k + 1, CLS[tgt]);
                eval_prompted = 0;
                if (++eval_k == EVAL_N) { eval_summary(); eval_on = 0; }
            }
        }
        /* steady 104 Hz rhythm; slots missed during a long inference are counted */
        next += PERIOD_TICKS;
        XTime t = now();
        if (t > next) {
            uint32_t k = (uint32_t)((t - next) / PERIOD_TICKS);
            missed += k;
            if (state == COLLECT) frag_gaps += k;
            next = t;
        }
        while (now() < next) { }
        if (measure(ax) != 0) { timeouts++; if (state == COLLECT) frag_gaps++; continue; }
        samples++;

        int64_t w2 = (int64_t)ax[3] * ax[3] + (int64_t)ax[4] * ax[4] + (int64_t)ax[5] * ax[5];
        if (show && samples % 13 == 0)            /* live view about 8 times per second (key 'w') */
            xil_printf("# a=%6d %6d %6d  g=%6d %6d %6d  |w|^2=%8d (start>%d)  state=%d above=%d fill=%d\r\n",
                       ax[0], ax[1], ax[2], ax[3], ax[4], ax[5], (int)(w2 >> 8), (int)(start_thr >> 8),
                       (int)state, above, ring_fill);
        if (state == WAIT) {
            memcpy(ring[ring_pos], ax, sizeof(ax));
            ring_pos = (ring_pos + 1) % PRE_LEN;
            if (ring_fill < PRE_LEN) ring_fill++;
            above = w2 > start_thr ? above + 1 : 0;
            if (above >= START_COUNT && ring_fill == PRE_LEN) {
                for (int i = 0; i < PRE_LEN; i++)                   /* 0.4 s before the start */
                    memcpy(frag[i], ring[(ring_pos + i) % PRE_LEN], sizeof(ax));
                n = PRE_LEN; state = COLLECT; t_trig = t;
                /* trigger feedback: ~20 chars fit into the 64-byte UART FIFO -> no wait, no lost sample */
                xil_printf("# trigger,%d,%u\r\n", nr + 1, us(t_trig - t_start) / 1000);
            }
        } else if (state == COLLECT) {
            memcpy(frag[n++], ax, sizeof(ax));
            if (n == FRAG_LEN) {
                int pred[2];
                int only = (eval_on && !idle_end && eval_model != 2) ? eval_model : -1;
                XTime t_comp = classify(++nr, t_trig, t_start, pred, only);
                uint32_t resp_ms = us(now() - t_trig) / 1000;
                if (idle_end) {
                    idle_trig++;
                    xil_printf("# IDLE: false trigger %u -> CNN %s, SNN %s\r\n", idle_trig, CLS[pred[0]], CLS[pred[1]]);
                } else if (eval_on && eval_prompted) {
                    int tgt = eval_seq[eval_k];
                    for (int m = 0; m < 2; m++) if (pred[m] >= 0) conf[m][tgt][pred[m]]++;
                    if (eval_model == 2)
                        xil_printf("E,%d,%s,CNN %s,SNN %s\r\n", eval_k + 1, CLS[tgt], CLS[pred[0]], CLS[pred[1]]);
                    else
                        xil_printf("E,%d,%s,%s %s,%s\r\n", eval_k + 1, CLS[tgt], MODEL_NAME[eval_model],
                                   CLS[pred[eval_model]], pred[eval_model] == tgt ? "ok" : "WRONG");
                    eval_comp_us += us(t_comp); eval_resp_ms += resp_ms; eval_trig++;
                    eval_prompted = 0;
                    if (++eval_k == EVAL_N) { eval_summary(); eval_on = 0; }
                }
                if (trace) { print_trace(); trace = 0; }
                state = REST; quiet = 0;
            }
        } else {                                                    /* REST: wait for rest */
            quiet = w2 < quiet_thr ? quiet + 1 : 0;
            if (quiet >= QUIET_SAMPLES) { state = WAIT; above = 0; ring_fill = 0; }
        }
    }
    cleanup_platform();
    return 0;
}

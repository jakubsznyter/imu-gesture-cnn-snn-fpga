/******************************************************************************
 * dfx_gesture.c - live gesture recognition with runtime CNN <-> SNN exchange (DFX) on PYNQ-Z2.
 * Based on live_gesture.c (system/firmware/live_gesture). Static PL: IMU (SPI + BRAM), FIR/IIR filter
 * filt_top, shutdown managers. Reconfigurable partition nn_rp: CNN OR SNN at 0x4001_0000.
 *
 *   IMU 104 Hz -> trigger -> fragment 3.5 s -> FIR in PL (ARM fallback)
 *   -> normalisation + windows (ARM) -> ACTIVE model in the partition -> UART
 *
 * Output: G,<nr>,<ms>,<model>,<filter>,<CLASS>,<inference us>  (only the active model)
 * Keys:  'c' = switch to CNN, 'n' = switch to SNN, 'p' = replay test of the active model,
 *        'd' = demo CNN -> SNN -> CNN with a replay test after every switch,
 *        't' = trace of the next gesture, 'w' = live view, 'r' = BRAM dump, 's' = stats
 * Switch report: "# dfx,<from>,<to>,<idle>,<isolate>,<pcap>,<reset>,<release>,<total us>,<lost sample slots>,<discarded>"
 * Replay report: "# replay,<model>,<bit-exact>/120,<class = reference>/120,<class = label>/120,<avg us>,<first us>"
 * Samples during a switch: sampling stops (single core, synchronous PCAP wait); the lost 104 Hz slots
 * are counted, a fragment being collected is DISCARDED and the trigger restarts from an empty
 * pre-trigger buffer. The filter needs no state across the switch: it is re-initialised from the first
 * sample of every fragment (deterministic, identical for CNN and SNN).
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
#include "dfx_runtime.h"
#include "tv_board.h"          /* 120 replay windows + CNN/SNN references (accel_test) */

#ifndef STDIN_BASEADDRESS
#define STDIN_BASEADDRESS 0xE0000000u   /* UART0 on the PYNQ-Z2 */
#endif

/* ----------------------------------------------------------- addresses ---- */
#define BRAM_BASE   0x40000000u    /* IMU: mailbox in BRAM */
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
    while ((Xil_In32(base + ACC_CTRL) & 0x02) == 0)
        if (now() - t0 > 100 * TIMEOUT_TICKS) {                 /* 100 ms: module broken / missing */
            xil_printf("# ERROR: accelerator 0x%08x does not finish\r\n", base);
            for (int k = 0; k < 8; k++) res[k] = -1;
            return 0;
        }
    XTime t1 = now();
    for (int k = 0; k < 8; k++) res[k] = (int32_t)Xil_In32(base + ACC_RES + 4 * k);
    Xil_Out32(base + ACC_CTRL, 0x10);
    return t1 - t0;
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

static void classify(int nr, XTime t_trig, XTime t_start)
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

    int64_t sum[5] = {0};
    XTime t_inf = 0, t_copy = 0;
    for (int w = 0; w < N_WIN_USED; w++) {
        XTime a = now();
        make_window(xn, w, win);
        Xil_DCacheFlushRange((UINTPTR)win, sizeof(win));       /* window: cache -> DDR */
        t_copy += now() - a;
        int32_t res[8];
        t_inf += run_accel(NN_BASE, res);                       /* active module in the partition */
        for (int k = 0; k < 5; k++) sum[k] += res[k];
    }
    XTime t3 = now();

    uint32_t t_ms = us(t_trig - t_start) / 1000;
    int best = 0;
    for (int k = 1; k < 5; k++) if (sum[k] > sum[best]) best = k;
    xil_printf("G,%d,%u,%s,%s,%s,%u\r\n", nr, t_ms, dfx_name(dfx_model()),
               FILT_NAME[FILTER_MODE], CLS[best], us(t_inf));
    xil_printf("# timing [us]: filter %u, normalize %u, windows+flush %u, %s %u, total %u\r\n",
               us(t1 - t0), us(t2 - t1), us(t_copy), dfx_name(dfx_model()), us(t_inf), us(t3 - t0));
}

/* ------------------------------------------------------------- DFX ---- */
/* Replay test: the same 120 normalised windows as C-sim / cosim / accel_test, compared bit for bit
 * with the reference of the ACTIVE model (Python fixed point). Proves that the right module is loaded
 * and works after the exchange. Returns the number of bit-exact windows. */
static int replay(XTime *first_done)
{
    int m = dfx_model();
    if (m == MODEL_NONE) { xil_printf("# replay: no module loaded\r\n"); return 0; }
    int ok = 0, cls_ok = 0, correct = 0;
    XTime tsum = 0;
    for (int i = 0; i < TV_N; i++) {
        memcpy(win, TV_X[i], sizeof(win));
        Xil_DCacheFlushRange((UINTPTR)win, sizeof(win));
        int32_t res[8];
        tsum += run_accel(NN_BASE, res);
        if (i == 0 && first_done) *first_done = now();
        const int32_t *exp = m == MODEL_CNN ? TV_CNN[i] : TV_SNN[i];
        int same = 1;
        for (int k = 0; k < 8; k++) if (res[k] != exp[k]) same = 0;
        ok += same; cls_ok += res[7] == exp[7]; correct += res[7] == TV_LABEL[i];
        if (!same) {                                            /* show every differing window */
            xil_printf("# replay diff window %d: got", i);
            for (int k = 0; k < 8; k++) xil_printf(" %d", res[k]);
            xil_printf(" | expected");
            for (int k = 0; k < 8; k++) xil_printf(" %d", exp[k]);
            xil_printf("\r\n");
        }
    }
    xil_printf("# replay,%s,%d/%d,%d/%d,%d/%d,%u\r\n", dfx_name(m), ok, TV_N, cls_ok, TV_N,
               correct, TV_N, us(tsum / TV_N));
    xil_printf("# >>> replay %s: %d/%d test windows bit-exact, %d/%d correct class, %u us per window\r\n",
               dfx_name(m), ok, TV_N, correct, TV_N, us(tsum / TV_N));
    return ok;
}

static uint32_t switches = 0, switch_lost = 0;

/* One exchange; returns the time in ticks (0 if nothing was done). */
static XTime do_switch(int model, int discarded)
{
    int from = dfx_model();
    dfx_times_t t;
    XTime a = now();
    int e = dfx_select(model, &t);
    XTime dt = now() - a;
    if (e) { xil_printf("# dfx ERROR %d: %s\r\n", e, dfx_error(e)); return dt; }
    if (from == model) { xil_printf("# dfx: %s already active\r\n", dfx_name(model)); return 0; }
    uint32_t lost = (uint32_t)(dt / PERIOD_TICKS) + 1;          /* 104 Hz slots without a sample */
    switches++; switch_lost += lost;
    xil_printf("# dfx,%s,%s,%u,%u,%u,%u,%u,%u,%u,%d\r\n", dfx_name(from), dfx_name(model), t.idle_us,
               t.isolate_us, t.pcap_us, t.reset_us, t.release_us, t.total_us, lost, discarded);
    xil_printf("# >>> DFX switch %s -> %s: %u.%02u ms in total\r\n", dfx_name(from), dfx_name(model),
               t.total_us / 1000, (t.total_us % 1000) / 10);
    xil_printf("# >>>   isolate %u us | PCAP load %u.%02u ms | reset %u us | release %u us\r\n",
               t.isolate_us, t.pcap_us / 1000, (t.pcap_us % 1000) / 10, t.reset_us, t.release_us);
    return dt;
}

/* Diagnostics of the first inference after a reconfiguration (window 0 differed once per switch).
 * 'x': switch to the other model, then run window 7, window 0, window 0 -> is it "first call" or "window 0"?
 * 'y': switch to the other model, pulse the PL reset (FCLK_RESET0 -> ap_rst_n of every PL block,
 *      IMU restarted too), then the full replay -> does a functional reset of the module fix it? */
static int probe_one(int i)
{
    memcpy(win, TV_X[i], sizeof(win));
    Xil_DCacheFlushRange((UINTPTR)win, sizeof(win));
    int32_t res[8];
    run_accel(NN_BASE, res);
    const int32_t *exp = dfx_model() == MODEL_CNN ? TV_CNN[i] : TV_SNN[i];
    int same = 1;
    for (int k = 0; k < 8; k++) if (res[k] != exp[k]) same = 0;
    xil_printf("#   probe %s window %d: %s (got %d %d %d, expected %d %d %d)\r\n", dfx_name(dfx_model()), i,
               same ? "OK" : "DIFF", res[0], res[1], res[5], exp[0], exp[1], exp[5]);
    return same;
}
static void diag(int with_reset)
{
    int to = dfx_model() == MODEL_CNN ? MODEL_SNN : MODEL_CNN;
    do_switch(to, 0);
    if (dfx_model() != to) return;
    if (with_reset) {
        xil_printf("# diag: PL reset pulse after the switch\r\n");
        reset_fpga_logic();
        replay(0);
    } else {
        xil_printf("# diag: first calls after the switch\r\n");
        probe_one(7); probe_one(0); probe_one(0);
    }
}

/* Demo required by the task: CNN -> SNN -> CNN, replay test after every exchange.
 * Downtime = from the switch request until the first replayed window has its result. */
static void demo(void)
{
    xil_printf("# demo: CNN -> SNN -> CNN, partial bitstream %u bytes each\r\n",
               dfx_partial_bytes(MODEL_CNN));
    const int seq[3] = {MODEL_CNN, MODEL_SNN, MODEL_CNN};
    for (int s = 0; s < 3; s++) {
        XTime a = now(), first = 0;
        do_switch(seq[s], 0);
        if (dfx_model() != seq[s]) { xil_printf("# demo stopped\r\n"); return; }
        replay(&first);
        uint32_t dt_us = us(first - a);
        xil_printf("# downtime,%s,%u us (switch + first inference)\r\n", dfx_name(seq[s]), dt_us);
        xil_printf("# >>> %s ready: first result %u.%02u ms after the switch started\r\n", dfx_name(seq[s]),
                   dt_us / 1000, (dt_us % 1000) / 10);
    }
    xil_printf("# demo done\r\n");
}

/* ------------------------------------------------------------ main ---- */
int main(void)
{
    init_platform();
    usleep(1000);                                   /* starts the xiltimer timer */
    xil_printf("\r\n# dfx_gesture: IMU %u Hz, filter %s in PL, CNN <-> SNN by DFX\r\n",
               SAMPLE_RATE_HZ, FILT_NAME[FILTER_MODE]);
    int e = dfx_init(MODEL_CNN);                    /* the full bitstream holds the CNN variant */
    xil_printf("# dfx init: %s, active %s, partial CNN %u B, SNN %u B\r\n", dfx_error(e),
               dfx_name(dfx_model()), dfx_partial_bytes(MODEL_CNN), dfx_partial_bytes(MODEL_SNN));
    reset_fpga_logic();
    int16_t ax[N_CH];
    if (measure(ax) != 0) { xil_printf("# ERROR: IMU logic does not answer\r\n"); return 1; }
    xil_printf("# WHO_AM_I = 0x%02x (expected 0x6c)\r\n", Xil_In32(BRAM_BASE + REG_WHOAMI) & 0xFF);
    dump_bram();
    xil_printf("# first measure: %d %d %d %d %d %d\r\n", ax[0], ax[1], ax[2], ax[3], ax[4], ax[5]);
    xil_printf("# output: G,gesture_nr,time_ms,model,filter,class,inference_us (%d window%s)\r\n", N_WIN_USED, N_WIN_USED > 1 ? "s" : "");
    replay(0);                                      /* is the module from the full bitstream OK? */
    xil_printf("# draw a gesture (start/end at rest); keys: 'c' CNN, 'n' SNN, 'p' replay test, 'd' demo CNN->SNN->CNN,\r\n"
               "#   't' = raw/FIR/IIR trace of next gesture, 'w' = live view, 's' = stats\r\n");

    const int64_t start_thr = (int64_t)(START_DPS * GYR_LSB_PER_DPS) * (int64_t)(START_DPS * GYR_LSB_PER_DPS);
    const int64_t quiet_thr = (int64_t)(QUIET_DPS * GYR_LSB_PER_DPS) * (int64_t)(QUIET_DPS * GYR_LSB_PER_DPS);

    int16_t ring[PRE_LEN][N_CH]; int ring_pos = 0, ring_fill = 0;
    enum { WAIT, COLLECT, REST } state = WAIT;
    int above = 0, quiet = 0, n = 0, nr = 0, trace = 0, show = 0;
    uint32_t samples = 0, timeouts = 0, missed = 0;
    uint32_t frag_gaps = 0;                 /* missed slots + timeouts while collecting a fragment */
    XTime t_start = now(), next = t_start, t_trig = 0;

    while (1) {
        /* key from the terminal (non-blocking) */
        if (XUartPs_IsReceiveData(STDIN_BASEADDRESS)) {
            char ch = XUartPs_ReadReg(STDIN_BASEADDRESS, XUARTPS_FIFO_OFFSET);
            if (ch == 't') { trace = 1; xil_printf("# trace on for next gesture\r\n"); }
            if (ch == 'w') { show = !show; xil_printf("# live view %s\r\n", show ? "on" : "off"); }
            if (ch == 'r') dump_bram();
            if (ch == 's') xil_printf("# stats: %u samples, %u timeouts, %u missed sample slots, %u gaps inside fragments, "
                                      "PL filter %s, active %s, %u switches, "
                                      "%u slots lost in switches\r\n",
                                      samples, timeouts, missed, frag_gaps,
                                      pl_filter_ok ? "on" : "OFF", dfx_name(dfx_model()), switches, switch_lost);
            if (ch == 'c' || ch == 'n' || ch == 'p' || ch == 'd' || ch == 'x' || ch == 'y') {
                int discarded = state == COLLECT ? n : 0;          /* samples of an unfinished fragment */
                if (ch == 'c') do_switch(MODEL_CNN, discarded);
                if (ch == 'n') do_switch(MODEL_SNN, discarded);
                if (ch == 'p') replay(0);
                if (ch == 'd') demo();
                if (ch == 'x') diag(0);
                if (ch == 'y') diag(1);
                /* restart acquisition: the fragment in progress is discarded, the pre-trigger buffer
                 * refills; the time of the break is not counted as missed samples of the live loop */
                state = WAIT; above = 0; ring_fill = 0; n = 0;
                next = now();
                if (discarded) xil_printf("# discarded unfinished fragment (%d samples)\r\n", discarded);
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
                classify(++nr, t_trig, t_start);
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

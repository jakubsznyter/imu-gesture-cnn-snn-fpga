/******************************************************************************
 * accel_test.c - test of the CNN and SNN accelerators on the board (PYNQ-Z2).
 *
 * For each of the 120 test windows (the same as in C-sim and co-simulation):
 *   1. copies the window to a DDR buffer and flushes the cache (the accelerator reads DDR
 *      through the HP0 port, bypassing the CPU cache),
 *   2. podaje akceleratorowi adres bufora, startuje go i czeka na ap_done,
 *   3. reads res[8] and compares it with the Python reference (bit-exact),
 *   4. measures the time from start to ap_done (global timer).
 * Result: number of matching windows and times (min / mean / max) for CNN and SNN.
 *
 * Register map (identical for both, from xcnn_top_hw.h / xsnn_top_hw.h):
 *   0x00 sterowanie: bit0 ap_start, bit1 ap_done, bit2 ap_idle, bit4 ap_continue
 *   0x10/0x14 window address (64 bits)  0x20..0x3c res[0..7]
 ******************************************************************************/
#include <stdint.h>
#include <string.h>
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xiltimer.h"
#include "tv_board.h"
#include "platform.h"
#include "sleep.h"

#define CNN_BASE   0x40010000u     // Address Editor in Vivado
#define SNN_BASE   0x40020000u
#define REG_CTRL   0x00
#define REG_X_LO   0x10
#define REG_X_HI   0x14
#define REG_RES    0x20

static const uint64_t TIMER_HZ = COUNTS_PER_SECOND;   // ten sam trik co w imu_stream.c

// window buffer in DDR, aligned to a cache line (32 B)
static int16_t win[TV_LEN] __attribute__((aligned(64)));

// Runs the accelerator at address base on the window win; returns the time in timer ticks.
static XTime run_accel(uint32_t base, int32_t res[8]) {
    XTime t0, t1;
    Xil_Out32(base + REG_X_LO, (uint32_t)(UINTPTR)win);
    Xil_Out32(base + REG_X_HI, 0);
    XTime_GetTime(&t0);
    Xil_Out32(base + REG_CTRL, 0x01);                            // ap_start
    while ((Xil_In32(base + REG_CTRL) & 0x02) == 0) { }          // czekaj na ap_done
    XTime_GetTime(&t1);
    for (int k = 0; k < 8; k++) res[k] = (int32_t)Xil_In32(base + REG_RES + 4 * k);
    Xil_Out32(base + REG_CTRL, 0x10);                            // ap_continue (gotowy na kolejne)
    return t1 - t0;
}

static uint32_t ticks_to_us(XTime t) { return (uint32_t)((t * 1000000ull) / TIMER_HZ); }

int main(void) {
    init_platform();
    // The timer (XTime_GetTime) starts only at the first use of a time function of the xiltimer
    // library (usleep() does it in imu_stream); here it is called explicitly and the timer is checked.
    XTime a, b;
    usleep(1000);
    XTime_GetTime(&a); usleep(10000); XTime_GetTime(&b);
    xil_printf("\r\n# timer check: usleep(10 ms) = %u us\r\n", ticks_to_us(b - a));
    xil_printf("\r\n# accel_test: %d test windows, CNN @ 0x%08x, SNN @ 0x%08x\r\n",
               TV_N, CNN_BASE, SNN_BASE);
    const char *name[2] = {"CNN", "SNN"};
    const uint32_t base[2] = {CNN_BASE, SNN_BASE};

    for (int m = 0; m < 2; m++) {
        int ok = 0, cls_ok = 0, correct = 0;
        XTime tmin = ~0ull, tmax = 0, tsum = 0;
        for (int i = 0; i < TV_N; i++) {
            memcpy(win, TV_X[i], sizeof(win));
            Xil_DCacheFlushRange((UINTPTR)win, sizeof(win));    // dane z cache -> DDR
            int32_t res[8];
            XTime t = run_accel(base[m], res);
            const int32_t *exp = m == 0 ? TV_CNN[i] : TV_SNN[i];
            int same = 1;
            for (int k = 0; k < 8; k++) if (res[k] != exp[k]) same = 0;
            ok += same; cls_ok += res[7] == exp[7]; correct += res[7] == TV_LABEL[i];
            if (!same && ok + 3 > i) {                           // show the first mismatches
                xil_printf("  %s window %d: got", name[m], i);
                for (int k = 0; k < 8; k++) xil_printf(" %d", res[k]);
                xil_printf(" | expected");
                for (int k = 0; k < 8; k++) xil_printf(" %d", exp[k]);
                xil_printf("\r\n");
            }
            if (t < tmin) tmin = t;
            if (t > tmax) tmax = t;
            tsum += t;
        }
        xil_printf("%s: bit-exact %d/%d | class = reference %d/%d | class = true label %d/%d\r\n",
                   name[m], ok, TV_N, cls_ok, TV_N, correct, TV_N);
        xil_printf("%s: latency min %u us, avg %u us, max %u us (start -> ap_done, %d runs)\r\n",
                   name[m], ticks_to_us(tmin), ticks_to_us(tsum / TV_N), ticks_to_us(tmax), TV_N);
    }
    xil_printf("# done\r\n");
    return 0;
}

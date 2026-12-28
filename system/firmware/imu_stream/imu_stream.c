/******************************************************************************
 * IMU streaming (PYNQ-Z2, LSM6DSO32 via FPGA SPI controller)
 *
 * Takes one IMU sample every 1/SAMPLE_RATE_HZ seconds and sends it to the PC
 * over UART (115200 8N1) as one CSV line:
 *
 *      seq,t_us,ax,ay,az,gx,gy,gz
 *
 *   seq   sample number (0, 1, 2, ...) -> a missing number = lost sample
 *   t_us  time of the measurement request in microseconds since start
 *   ax..gz raw signed 16-bit values (accel 0.122 mg/LSB at +/-4 g,
 *          gyro 8.75 mdps/LSB at +/-250 dps)
 *
 * Sensor runs at ODR 208 Hz (accel LPF2 = ODR/4 = 52 Hz, gyro LPF ~67 Hz),
 * the CPU reads it at 104 Hz: every read sees a fresh sample, so there are
 * no duplicated samples and almost no aliasing above the 52 Hz Nyquist limit.
 *
 * Lines starting with '#' are comments / status messages, not data.
 *
 * FPGA mailbox in the shared BRAM (byte offsets):
 *   0x00 REQUEST (CPU)   0x08 STATUS bit31 = done (FPGA)   0x0C WHO_AM_I
 *   0x10..0x18 accel X,Y,Z   0x1C..0x24 gyro X,Y,Z
 ******************************************************************************/
#include <stdint.h>
#include "platform.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xparameters.h"
#include "xiltimer.h"          /* XTime_GetTime(), COUNTS_PER_SECOND */
#include "sleep.h"

/* ---------------------------------------------------------------- BRAM ---- */
#ifndef BRAM_BASE_ADDR
  #if defined(XPAR_AXI_BRAM_CTRL_0_S_AXI_BASEADDR)
    #define BRAM_BASE_ADDR XPAR_AXI_BRAM_CTRL_0_S_AXI_BASEADDR
  #elif defined(XPAR_AXI_BRAM_CTRL_0_BASEADDR)
    #define BRAM_BASE_ADDR XPAR_AXI_BRAM_CTRL_0_BASEADDR
  #else
    #define BRAM_BASE_ADDR 0x40000000
  #endif
#endif

#define REG_REQUEST   0x00
#define REG_STATUS    0x08
#define REG_WHOAMI    0x0C
#define REG_AXES      0x10      /* 6 words: ax ay az gx gy gz */
#define STATUS_DONE   0x80000000u

/* ------------------------------------------------------------- timing ---- */
#define SAMPLE_RATE_HZ   104u          /* read rate; sensor ODR = 208 Hz */
/* COUNTS_PER_SECOND comes from the BSP and may be an expression without
 * brackets (e.g. "FREQ / 2"), so copy it into a variable first: then every
 * calculation below uses the complete value. */
static const uint64_t TIMER_HZ = COUNTS_PER_SECOND;
#define PERIOD_TICKS     ((XTime)(TIMER_HZ / SAMPLE_RATE_HZ))
#define TIMEOUT_TICKS    ((XTime)(TIMER_HZ / 1000u))           /* 1 ms        */

static inline uint32_t bram_read(uint32_t off)              { return Xil_In32(BRAM_BASE_ADDR + off); }
static inline void     bram_write(uint32_t off, uint32_t v) { Xil_Out32(BRAM_BASE_ADDR + off, v); }

static inline XTime now(void)
{
    XTime t;
    XTime_GetTime(&t);
    return t;
}

/* timer ticks -> microseconds (64-bit math, no rounding drift) */
static inline uint32_t ticks_to_us(XTime ticks)
{
    return (uint32_t)((ticks * 1000000ull) / TIMER_HZ);
}

/* Reset the PL logic through the Zynq SLCR registers (same as the old code):
 * the SPI controller then configures the sensor again (~1.3 ms). */
static void reset_fpga_logic(void)
{
    Xil_Out32(0xF8000008, 0xDF0D);   /* SLCR unlock        */
    Xil_Out32(0xF8000240, 0x0F);     /* assert FPGA resets */
    usleep(10000);
    Xil_Out32(0xF8000240, 0x00);     /* release            */
    Xil_Out32(0xF8000004, 0x767B);   /* SLCR lock          */
    usleep(200000);                  /* sensor configuration + settling */
}

/* One measurement: ask the FPGA, wait (tight loop) for STATUS bit 31,
 * stop it at once (REQUEST = 0) and copy the 6 axes.
 * Returns 0 on success, -1 on timeout. */
static int measure(int32_t axes[6])
{
    bram_write(REG_STATUS, 0);
    bram_write(REG_REQUEST, 1);

    XTime t0 = now();
    while ((bram_read(REG_STATUS) & STATUS_DONE) == 0) {
        if (now() - t0 > TIMEOUT_TICKS) {
            bram_write(REG_REQUEST, 0);
            return -1;
        }
    }
    /* While REQUEST /= 0 the FPGA starts the next measurement immediately;
     * clear it and read the axes before the FPGA overwrites them (~35 us). */
    bram_write(REG_REQUEST, 0);
    for (int i = 0; i < 6; i++)
        axes[i] = (int32_t)bram_read(REG_AXES + 4u * i);
    return 0;
}

int main(void)
{
    init_platform();

    xil_printf("\r\n# IMU stream, %u Hz (sensor ODR 208 Hz), UART 115200 8N1\r\n", SAMPLE_RATE_HZ);
    reset_fpga_logic();

    /* first measurement = check that the FPGA logic answers */
    int32_t axes[6];
    if (measure(axes) != 0) {
        xil_printf("# ERROR: FPGA does not answer (STATUS bit 31 never set) - bitstream loaded?\r\n");
        return 1;
    }
    xil_printf("# WHO_AM_I = 0x%02x (expected 0x6c)\r\n", bram_read(REG_WHOAMI) & 0xFF);
    xil_printf("# accel 0.122 mg/LSB, gyro 8.75 mdps/LSB\r\n");
    xil_printf("# timer %u Hz, period %u ticks\r\n", (unsigned)TIMER_HZ, (unsigned)PERIOD_TICKS);
    xil_printf("seq,t_us,ax,ay,az,gx,gy,gz\r\n");

    uint32_t seq = 0, overruns = 0;
    XTime start = now();
    XTime next  = start;

    while (1) {
        /* wait for the next sampling instant */
        next += PERIOD_TICKS;
        XTime t = now();
        if (t > next) {
            /* we are late (printing took too long): note it, resynchronise */
            overruns++;
            xil_printf("# overrun %u at seq %u\r\n", overruns, seq);
            next = t;
        }
        while (now() < next) { }

        XTime t_req = now();
        if (measure(axes) == 0) {
            xil_printf("%u,%u,%d,%d,%d,%d,%d,%d\r\n",
                       seq, ticks_to_us(t_req - start),
                       axes[0], axes[1], axes[2], axes[3], axes[4], axes[5]);
        } else {
            xil_printf("# timeout at seq %u\r\n", seq);
        }
        seq++;
    }

    cleanup_platform();
    return 0;
}
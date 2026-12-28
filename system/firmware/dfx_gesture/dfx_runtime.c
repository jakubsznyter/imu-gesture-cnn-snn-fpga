/* dfx_runtime.c - see dfx_runtime.h. Switching sequence (AMD PG377):
 *   1. no new inference is started (the caller runs everything synchronously) and the
 *      accelerator must report ap_idle -> no AXI transfer of the old module is in flight
 *   2. isolation: request shutdown on BOTH managers, wait until each reports "in shutdown"
 *   3. partial bitstream through the PCAP (XDcfg DMA), wait for DMA done + configuration DONE
 *   4. RESET_AFTER_RECONFIG (pblock) loads the INIT values, then a functional reset pulse
 *      (SLCR FPGA_RST_CTRL bit 1 = FCLK_RESET1_N -> proc_sys_reset rp_reset -> nn_rp/ap_rst_n), still
 *      isolated.
 *   5. release: memory path first, then control path; wait for pass-through
 *   6. new accelerator must report ap_idle before it is used
 * On any failure both paths stay isolated and MODEL_NONE is reported (no access to the partition). */
#include <string.h>
#include "dfx_runtime.h"
#include "partial_images.h"
#include "xdevcfg.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "xparameters.h"
#include "xiltimer.h"

#define SD_REQUEST     (1u << 0)        /* PG377: write 1 = shutdown, 0 = pass-through */
#define SD_IN_SHUTDOWN (1u << 1)        /* read: both channels in shutdown */
#define SD_ALL_BITS    0xFu             /* requested | in shutdown | write sd | read sd */
#define AP_CTRL        0x00u
#define AP_IDLE        (1u << 2)
#define WAIT_US        100000u          /* 100 ms per step */
#define PCAP_WAIT_US   1000000u         /* 1 s for the PCAP transfer */
#define SLCR_LOCK      0xF8000004u
#define SLCR_UNLOCK    0xF8000008u
#define FPGA_RST_CTRL  0xF8000240u      /* bit n = FCLK_RESETn (1 = reset asserted) */
#define RP_RESET_BIT   (1u << 1)        /* FCLK_RESET1_N: only the partition (rp_reset in the BD) */

enum { E_OK = 0, E_INIT = -1, E_BUSY = -2, E_ISOLATE = -3, E_PCAP = -4, E_PCAP_TIMEOUT = -5,
       E_RELEASE = -6, E_NOT_IDLE = -7, E_FAILED = -8, E_MODEL = -9 };

static XDcfg pcap;
static int active = MODEL_NONE, failed = 0;

static XTime now(void) { XTime t; XTime_GetTime(&t); return t; }
static uint32_t us_since(XTime t0)
{
    return (uint32_t)(((uint64_t)(now() - t0) * 1000000ull) / (uint64_t)(COUNTS_PER_SECOND));
}
static int wait_bits(uint32_t addr, uint32_t mask, uint32_t value, uint32_t limit_us)
{
    XTime t0 = now();
    do { if ((Xil_In32(addr) & mask) == value) return 1; } while (us_since(t0) < limit_us);
    return 0;
}
static void busy_us(uint32_t n) { XTime t0 = now(); while (us_since(t0) < n) { } }

/* Functional reset of the reconfigurable module only (IMU, filter, interconnect keep running). */
static void rp_reset_pulse(void)
{
    Xil_Out32(SLCR_UNLOCK, 0xDF0D);
    uint32_t v = Xil_In32(FPGA_RST_CTRL);
    Xil_Out32(FPGA_RST_CTRL, v | RP_RESET_BIT);
    busy_us(2);                                  /* proc_sys_reset needs >= 4 clocks (here 200) */
    Xil_Out32(FPGA_RST_CTRL, v & ~RP_RESET_BIT);
    Xil_Out32(SLCR_LOCK, 0x767B);
    busy_us(2);                                  /* rp_reset releases ap_rst_n ~16 clocks later */
}

static int fail(int code)
{
    Xil_Out32(DFX_CTRL_SD, SD_REQUEST);         /* keep the partition isolated */
    Xil_Out32(DFX_MEM_SD, SD_REQUEST);
    active = MODEL_NONE; failed = 1;
    return code;
}

const char *dfx_name(int m) { return m == MODEL_CNN ? "CNN" : m == MODEL_SNN ? "SNN" : "NONE"; }
int dfx_model(void) { return active; }
uint32_t dfx_partial_bytes(int m) { return m == MODEL_CNN ? CNN_PARTIAL_LEN : SNN_PARTIAL_LEN; }

const char *dfx_error(int e)
{
    switch (e) {
    case E_OK: return "ok";                   case E_INIT: return "PCAP init failed";
    case E_BUSY: return "accelerator not idle"; case E_ISOLATE: return "shutdown manager timeout";
    case E_PCAP: return "PCAP transfer error"; case E_PCAP_TIMEOUT: return "PCAP timeout";
    case E_RELEASE: return "release timeout";  case E_NOT_IDLE: return "new module not idle";
    case E_FAILED: return "earlier failure - power-cycle / reload the full bitstream";
    case E_MODEL: return "unknown model";
    default: return "?";
    }
}

int dfx_init(int model_in_full_bitstream)
{
    XDcfg_Config *cfg = XDcfg_LookupConfig(XPAR_XDEVCFG_0_BASEADDR);
    if (!cfg || XDcfg_CfgInitialize(&pcap, cfg, cfg->BaseAddr) != XST_SUCCESS) return fail(E_INIT);
    /* the images are constant data in DDR, sent by the PCAP DMA directly (no copy):
     * one flush after loading the program is enough, they are never written */
    Xil_DCacheFlushRange((UINTPTR)cnn_partial, CNN_PARTIAL_LEN);
    Xil_DCacheFlushRange((UINTPTR)snn_partial, SNN_PARTIAL_LEN);
    Xil_Out32(DFX_MEM_SD, 0);                    /* both paths pass-through */
    Xil_Out32(DFX_CTRL_SD, 0);
    active = model_in_full_bitstream;            /* the full bitstream contains the CNN variant */
    failed = 0;
    return E_OK;
}

static int load_partial(int model)
{
    const uint8_t *img = model == MODEL_CNN ? cnn_partial : snn_partial;
    uint32_t bytes = dfx_partial_bytes(model);
    /* do not touch PROG_B, the PS-PL level shifters or the static reset (A2 runtime) */
    XDcfg_EnablePCAP(&pcap);
    XDcfg_SelectPcapInterface(&pcap);
    XDcfg_WriteReg(pcap.Config.BaseAddr, XDCFG_MCTRL_OFFSET,
                   XDcfg_ReadReg(pcap.Config.BaseAddr, XDCFG_MCTRL_OFFSET) & ~XDCFG_MCTRL_PCAP_LPBK_MASK);
    XDcfg_IntrClear(&pcap, XDCFG_IXR_ALL_MASK);
    if (XDcfg_IsDmaBusy(&pcap) == XST_SUCCESS) return E_PCAP;          /* SUCCESS = busy here */
    if (XDcfg_Transfer(&pcap, (void *)img, bytes / 4u, (void *)XDCFG_DMA_INVALID_ADDRESS, 0,
                       XDCFG_NON_SECURE_PCAP_WRITE) != XST_SUCCESS) return E_PCAP;
    const uint32_t done = XDCFG_IXR_DMA_DONE_MASK | XDCFG_IXR_D_P_DONE_MASK | XDCFG_IXR_PCFG_DONE_MASK;
    XTime t0 = now();
    do {
        uint32_t irq = XDcfg_IntrGetStatus(&pcap);
        if (irq & XDCFG_IXR_ERROR_FLAGS_MASK) return E_PCAP;
        if ((irq & done) == done)
            return (XDcfg_ReadReg(pcap.Config.BaseAddr, XDCFG_STATUS_OFFSET) & XDCFG_STATUS_PCFG_INIT_MASK)
                   ? E_OK : E_PCAP;
    } while (us_since(t0) < PCAP_WAIT_US);
    return E_PCAP_TIMEOUT;
}

int dfx_select(int model, dfx_times_t *t)
{
    memset(t, 0, sizeof(*t));
    if (model != MODEL_CNN && model != MODEL_SNN) return E_MODEL;
    if (failed) return E_FAILED;
    if (model == active) return E_OK;
    XTime t0 = now(), a;

    /* 1. the old module must be idle (all calls are synchronous, so this is only a check) */
    a = now();
    if (!wait_bits(NN_BASE + AP_CTRL, AP_IDLE, AP_IDLE, WAIT_US)) return fail(E_BUSY);
    t->idle_us = us_since(a);

    /* 2. isolate the partition */
    a = now();
    Xil_Out32(DFX_CTRL_SD, SD_REQUEST);
    Xil_Out32(DFX_MEM_SD, SD_REQUEST);
    if (!wait_bits(DFX_CTRL_SD, SD_IN_SHUTDOWN, SD_IN_SHUTDOWN, WAIT_US) ||
        !wait_bits(DFX_MEM_SD, SD_IN_SHUTDOWN, SD_IN_SHUTDOWN, WAIT_US)) return fail(E_ISOLATE);
    t->isolate_us = us_since(a);

    /* 3. partial bitstream */
    a = now();
    int e = load_partial(model);
    if (e) return fail(e);
    t->pcap_us = us_since(a);

    /* 4. functional reset of the new module (partition still isolated) */
    a = now();
    rp_reset_pulse();
    t->reset_us = us_since(a);

    /* 5./6. release: memory path first, then control, then the new module must be idle */
    a = now();
    Xil_Out32(DFX_MEM_SD, 0);
    if (!wait_bits(DFX_MEM_SD, SD_ALL_BITS, 0, WAIT_US)) return fail(E_RELEASE);
    Xil_Out32(DFX_CTRL_SD, 0);
    if (!wait_bits(DFX_CTRL_SD, SD_ALL_BITS, 0, WAIT_US)) return fail(E_RELEASE);
    if (!wait_bits(NN_BASE + AP_CTRL, AP_IDLE, AP_IDLE, WAIT_US)) return fail(E_NOT_IDLE);
    t->release_us = us_since(a);

    active = model;
    t->total_us = us_since(t0);
    return E_OK;
}

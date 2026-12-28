/* dfx_runtime.h - CNN <-> SNN exchange in the reconfigurable partition nn_rp (DFX).
 * Address map:
 *   0x4001_0000  active accelerator (CNN or SNN, identical register map)
 *   0x4002_0000  DFX AXI Shutdown Manager, control path (GP0 -> RP s_axi_control)
 *   0x4004_0000  DFX AXI Shutdown Manager, memory path  (RP m_axi_gmem -> HP0 DDR)
 * Partial bitstreams: partial_images.h (scripts/bin_to_header.py), loaded through the PCAP. */
#ifndef DFX_RUNTIME_H
#define DFX_RUNTIME_H
#include <stdint.h>

#define NN_BASE        0x40010000u
#define DFX_CTRL_SD    0x40020000u
#define DFX_MEM_SD     0x40040000u

enum { MODEL_CNN = 0, MODEL_SNN = 1, MODEL_NONE = -1 };

typedef struct {
    uint32_t idle_us;      /* wait until the accelerator is idle (no transfer in flight) */
    uint32_t isolate_us;   /* both shutdown managers report "in shutdown" */
    uint32_t pcap_us;      /* partial bitstream through the PCAP until configuration DONE */
    uint32_t reset_us;     /* functional reset of the new module (FCLK_RESET1_N -> rp_reset -> ap_rst_n) */
    uint32_t release_us;   /* memory then control path back to pass-through + accelerator idle */
    uint32_t total_us;     /* whole switch */
} dfx_times_t;

int dfx_init(int model_in_full_bitstream);   /* 0 = ok */
int dfx_model(void);                          /* MODEL_CNN / MODEL_SNN / MODEL_NONE (after a failure) */
int dfx_select(int model, dfx_times_t *t);    /* 0 = ok (also when already active), < 0 = error */
const char *dfx_error(int code);
const char *dfx_name(int model);
uint32_t dfx_partial_bytes(int model);

#endif

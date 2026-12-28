# FPGA-Accelerated Hand-Gesture Recognition Using IMU Data: CNN vs SNN

Mini project, SDU, December 2026. Author: Jakub Sznyter.

A PYNQ-Z2 board (Zynq-7020) recognises five hand gestures (circle, square, triangle, stroke, idle) from an
LSM6DSO32 inertial sensor. The signal is filtered in the programmable logic and classified by two HLS accelerators,
a 1D CNN and a spiking network (SNN). Both can work side by side, or be exchanged at runtime in one partition (DFX).

```
LSM6DSO32 --SPI--> PL logic + BRAM --> ARM: trigger, 3.5 s fragment --> PL: FIR filter
      --> ARM: normalisation, 3 windows of 338 samples --> PL: CNN / SNN --> class on the UART
```

## Main results

| | CNN | SNN |
|---|---|---|
| Test recordings, same sessions (40) | 95.0 % | 91.7 % |
| Test recordings, new session (100) | 88.0 % | 82.0 % |
| Live on the board (50 gestures) | 47/50 | 43/50 |
| Inference per window / per gesture (3 windows) | 8.79 / 26.4 ms | 0.79 / 2.4 ms |
| Parameters | 8405 | 1157 |
| LUT / FF / BRAM36 / DSP | 6118 / 5553 / 35.5 / 101 | 3631 / 4823 / 2 / 3 |

FIR filter, 100 MHz, 16-bit fixed point; test accuracies are means over 3 training seeds.
DFX switch CNN <-> SNN: 20.2 ms, partial bitstream 2.51 MB.

## Running it on the board

The DFX version shows the whole system: live recognition with the CNN, the exchange, and the SNN. All hardware files are
ready in the repository, so Vivado is not needed.

Needed: PYNQ-Z2 (boot jumper on JTAG), LSM6DSO32 on PMOD B (CS W14, MISO Y14, MOSI T11, SCLK T10), micro-USB cable,
Vitis 2026.1, Python 3.

1. In the repository folder, prepare the partial bitstreams for the firmware:
   ```bash
   python3 system/scripts/bin_to_header.py
   ```
2. In Vitis, create a platform from `system/output_dfx/imu_dfx.xsa` (standalone, `ps7_cortexa9_0`) and build it.
3. Create an application `dfx_gesture` on this platform from the *Hello World* template.
4. Replace the template code:
   ```bash
   SRC=<vitis workspace>/dfx_gesture/src
   rm $SRC/helloworld.c
   cp system/firmware/dfx_gesture/* system/firmware/common/* filters/imu_filters.* filters/filter_coeffs.h $SRC/
   ```
5. In `UserConfig.cmake`, list the sources: `dfx_gesture.c`, `dfx_runtime.c`, `pipeline.c`, `imu_filters.c`, `platform.c`.
6. Open a serial terminal at 115200 baud (for example `picocom -b 115200 /dev/ttyUSB1`).
7. Build and run the application. It starts with the CNN.
8. Hold the board vertically and still, draw a circle, square, triangle or straight stroke, and stop.
   The result appears about 3 s after the start of the movement.
9. Press `n` to load the SNN and draw again. Press `c` to go back to the CNN.

### Reading the output
```
# trigger,6,45361                                          movement detected (gesture 6)
G,6,45361,CNN,FIR,CIRCLE,26375                             result
# timing [us]: filter 107, normalize 477, ..., total 27339
# >>> DFX switch CNN -> SNN: 20.22 ms in total             after pressing n
G,7,52498,SNN,FIR,STROKE,2379
```
`G, gesture number, time since start [ms], network, filter, recognised class, inference time [us]`

| Key | Function |
|---|---|
| `n` / `c` | load the SNN / CNN |
| `p` | check the active network on 120 stored windows (expected: 120/120 bit-exact) |
| `d` | demo: CNN, SNN, CNN with the check after every exchange |
| `t` | print the raw / FIR / IIR signals of the next gesture |

## Folders

| Folder | Contents |
|---|---|
| [`dataset`](dataset) | 200 labelled recordings (5 gestures, 2 sessions, 3.5 s at 104 Hz) and the recording scripts |
| [`filters`](filters) | FIR / IIR design (`design_filters.py`), fixed-point coefficients, C code and its verification |
| [`models`](models) | preprocessing, spike encoding, CNN, SNN, trained weights; training: `train_all.sh`, raw / FIR / IIR comparison: `compare_filters.py`, export to HLS: `export_hls.py` |
| [`hls`](hls) | accelerators (CNN, SNN, filter), testbenches (`run_*_csim.sh`), test vectors, reports; packaged IP cores in `ip/*.zip` |
| [`system`](system) | VHDL, Vivado projects (`vivado`, `vivado_dfx`), firmware, bitstreams, reports, live tests (`scripts/live_eval.py`, `live_results`) |

To rebuild the hardware, unpack every `hls/ip/<name>_top.zip` to `hls/ip/<name>_top`, install the board files from
`system/board_files`, open the Vivado 2026.1 project and run *Generate Bitstream*.

// tb_filt.cpp - testbench for filt_top.
// For every fragment of ../data/tv_filt_raw.txt (40 held-out test recordings + 4 full-scale synthetic):
//   PL  filt_top (this HLS code)                      FIR / IIR / RAW
//   PS  imu_filters.c (the code running on the ARM)   FIR / IIR
//   Python fixed-point reference (tv_filt_fir/iir.txt)
// must all be identical bit for bit. Return 0 = PASS (needed by C/RTL co-simulation).
// Optional argv[1] = number of fragments (co-simulation uses fewer, it is slow).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include "filt.h"
extern "C" {
#include "imu_filters.h"
}

static bool read_frag(std::ifstream &f, int16_t x[FRAG_WORDS]) {
    for (int i = 0; i < FRAG_WORDS; i++) {
        long v;
        if (!(f >> v)) return false;
        x[i] = (int16_t)v;
    }
    return true;
}

int main(int argc, char **argv) {
    const char *dir = "../data/";
    std::ifstream fr(std::string(dir) + "tv_filt_raw.txt"), ff(std::string(dir) + "tv_filt_fir.txt"),
                  fi(std::string(dir) + "tv_filt_iir.txt");
    if (!fr || !ff || !fi) {
        // co-simulation runs in another folder: try the file names alone (copied as tb files)
        fr.open("tv_filt_raw.txt"); ff.open("tv_filt_fir.txt"); fi.open("tv_filt_iir.txt");
        if (!fr || !ff || !fi) { printf("missing tv_filt_*.txt - run make_tv_filt.py\n"); return 1; }
    }
    int max_n = argc > 1 ? atoi(argv[1]) : 1000000;

    static int16_t raw[FRAG_WORDS], efir[FRAG_WORDS], eiir[FRAG_WORDS], out[FRAG_WORDS];
    int n = 0, bad_pl_fir = 0, bad_pl_iir = 0, bad_pl_raw = 0, bad_ps_fir = 0, bad_ps_iir = 0;
    while (n < max_n && read_frag(fr, raw) && read_frag(ff, efir) && read_frag(fi, eiir)) {
        bool ok;
        filt_top(raw, out, FILT_FIR);                       // PL, FIR
        ok = true;
        for (int i = 0; i < FRAG_WORDS; i++) ok &= out[i] == efir[i];
        bad_pl_fir += !ok;
        filt_top(raw, out, FILT_IIR);                       // PL, IIR
        ok = true;
        for (int i = 0; i < FRAG_WORDS; i++) ok &= out[i] == eiir[i];
        bad_pl_iir += !ok;
        filt_top(raw, out, FILT_RAW);                       // PL, raw path
        ok = true;
        for (int i = 0; i < FRAG_WORDS; i++) ok &= out[i] == raw[i];
        bad_pl_raw += !ok;

        bool okf = true, oki = true;                        // PS code (imu_filters.c)
        for (int c = 0; c < N_CH; c++) {
            fir_state_t fs; iir_state_t is;
            fir_init(&fs, raw[c]); iir_init(&is, raw[c]);
            for (int t = 0; t < FRAG_LEN; t++) {
                okf &= fir_step(&fs, raw[t * N_CH + c]) == efir[t * N_CH + c];
                oki &= iir_step(&is, raw[t * N_CH + c]) == eiir[t * N_CH + c];
            }
        }
        bad_ps_fir += !okf; bad_ps_iir += !oki;
        if (bad_pl_fir + bad_pl_iir + bad_pl_raw + bad_ps_fir + bad_ps_iir && n < 3)
            printf("fragment %d: mismatch\n", n);
        n++;
    }
    printf("filt C-sim: %d fragments x %d samples\n", n, FRAG_WORDS);
    printf("  PL FIR == Python: %d/%d   PL IIR == Python: %d/%d   PL RAW == input: %d/%d\n",
           n - bad_pl_fir, n, n - bad_pl_iir, n, n - bad_pl_raw, n);
    printf("  PS FIR == Python: %d/%d   PS IIR == Python: %d/%d\n", n - bad_ps_fir, n, n - bad_ps_iir, n);
    int bad = bad_pl_fir + bad_pl_iir + bad_pl_raw + bad_ps_fir + bad_ps_iir;
    printf("%s\n", bad == 0 && n > 0 ? "PASS (bit-exact)" : "FAIL");
    return bad == 0 && n > 0 ? 0 : 1;
}

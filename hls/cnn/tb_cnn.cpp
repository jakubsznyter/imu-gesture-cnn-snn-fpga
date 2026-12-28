// Testbench: reads the test windows and the expected logits (fixed-point reference from Python)
// and checks that cnn_top gives IDENTICAL bits.
#include <cstdio>
#include <fstream>
#include <string>
#include "cnn.h"

#include <cstdlib>

int main(int argc, char **argv) {
    int max_win = argc > 1 ? atoi(argv[1]) : 1000000;   // how many windows to check (default: all)
    std::ifstream fin, fexp;
    auto openf = [](std::ifstream &f, const char *name) {
        f.open(name);                                                // Vitis: pliki obok testu
        if (!f.is_open()) { f.clear(); f.open((std::string("../data/") + name).c_str()); }   // g++ z folderu cnn/
    };
    openf(fin, "tv_input.txt"); openf(fexp, "tv_cnn_expected.txt");
    if (!fin || !fexp) { printf("missing files ../data/tv_*.txt\n"); return 1; }
    static x_t x[N_CH][T_WIN];
    int n = 0, bad_val = 0, bad_cls = 0;
    long long v;
    while (n < max_win && fin >> v) {
        x[0][0] = v / 2048.0;                              // x_t: 11 fractional bits -> divide by 2^11
        for (int i = 1; i < N_CH * T_WIN; i++) { fin >> v; x[i / T_WIN][i % T_WIN] = v / 2048.0; }

        int res[N_RES];
        cnn_top(x, res);

        long long e[N_CLS], ecls; int cls = res[7];
        for (int k = 0; k < N_CLS; k++) fexp >> e[k];
        fexp >> ecls;
        bool ok = true;
        for (int k = 0; k < N_CLS; k++) {
            if (res[k] != e[k]) ok = false;                  // surowe bity logitu (x 2^8)
        }
        if (!ok) { bad_val++; if (bad_val <= 3) printf("window %d: logits differ from the reference\n", n); }
        if (cls != ecls) bad_cls++;
        n++;
    }
    printf("CNN C-sim: %d windows | logits bit-exact: %d/%d | class equal: %d/%d\n",
           n, n - bad_val, n, n - bad_cls, n);
    return (bad_val == 0 && bad_cls == 0) ? 0 : 1;
}

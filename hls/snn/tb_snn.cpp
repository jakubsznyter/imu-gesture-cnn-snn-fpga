// Testbench: reads the test windows and the expected SNN results (fixed-point reference from Python)
// and checks the output sums (bit-exact), the spike counts and the class.
#include <cstdio>
#include <fstream>
#include <string>
#include "snn.h"

#include <cstdlib>

int main(int argc, char **argv) {
    int max_win = argc > 1 ? atoi(argv[1]) : 1000000;   // how many windows to check (default: all)
    std::ifstream fin, fexp;
    auto openf = [](std::ifstream &f, const char *name) {
        f.open(name);                                                // Vitis: pliki obok testu
        if (!f.is_open()) { f.clear(); f.open((std::string("../data/") + name).c_str()); }   // g++ z folderu snn/
    };
    openf(fin, "tv_input.txt"); openf(fexp, "tv_snn_expected.txt");
    if (!fin || !fexp) { printf("missing files ../data/tv_*.txt\n"); return 1; }
    static x_t x[N_CH][T_WIN];
    int n = 0, bad_val = 0, bad_spk = 0, bad_cls = 0;
    long long v;
    while (n < max_win && fin >> v) {
        x[0][0] = v / 2048.0;
        for (int i = 1; i < N_CH * T_WIN; i++) { fin >> v; x[i / T_WIN][i % T_WIN] = v / 2048.0; }

        int res[N_RES];
        snn_top(x, res);
        int n_in = res[5], n_hid = res[6];

        long long e[N_CLS], e_in, e_hid, ecls; int cls = res[7];
        for (int k = 0; k < N_CLS; k++) fexp >> e[k];
        fexp >> e_in >> e_hid >> ecls;
        bool ok = true;
        for (int k = 0; k < N_CLS; k++) {
            if (res[k] != e[k]) ok = false;                  // surowe bity sumy (x 2^18)
        }
        if (!ok) { bad_val++; if (bad_val <= 3) printf("window %d: sums differ from the reference\n", n); }
        if (n_in != e_in || n_hid != e_hid) {
            bad_spk++;
            if (bad_spk <= 3) printf("window %d: spikes %d/%d, expected %lld/%lld\n", n, n_in, n_hid, e_in, e_hid);
        }
        if (cls != ecls) bad_cls++;
        n++;
    }
    printf("SNN C-sim: %d windows | sums bit-exact: %d/%d | spike counts: %d/%d | class: %d/%d\n",
           n, n - bad_val, n, n - bad_spk, n, n - bad_cls, n);
    return (bad_val == 0 && bad_spk == 0 && bad_cls == 0) ? 0 : 1;
}

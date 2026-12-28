/* test_filters.c - runs the C filters on one recording (CSV from dataset)
 * and prints:  raw  fir  iir  for every sample and channel.
 * Build:  gcc -O2 -o test_filters test_filters.c imu_filters.c
 * Use:    ./test_filters file.csv > out.txt   (compare with Python: verify_c.py) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "imu_filters.h"

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s recording.csv\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 1; }

    fir_state_t fir[IMU_CHANNELS];
    iir_state_t iir[IMU_CHANNELS];
    char line[256];
    int first = 1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == 's') continue;        /* comments, header */
        long v[8];
        if (sscanf(line, "%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld",
                   &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]) != 8) continue;
        for (int c = 0; c < IMU_CHANNELS; c++) {
            int16_t x = (int16_t)v[2 + c];
            if (first) { fir_init(&fir[c], x); iir_init(&iir[c], x); }
            int16_t yf = fir_step(&fir[c], x);
            int16_t yi = iir_step(&iir[c], x);
            printf("%d %d %d%c", x, yf, yi, c == IMU_CHANNELS - 1 ? '\n' : ' ');
        }
        first = 0;
    }
    fclose(f);
    return 0;
}

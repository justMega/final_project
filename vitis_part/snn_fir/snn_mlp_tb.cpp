// Testbench for imu_snn: runs the held-out test windows from test_vectors.txt
// (written by py_code/export_fpga.py) and compares the HLS result with PyTorch.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "snn.h"

static const char *CLASS_NAMES[N_CLASSES] = {"circle", "square", "triangle", "stroke", "idle"};

int main()
{
    std::ifstream f("test_vectors.txt");
    if (!f.is_open()) {
        std::cerr << "Cannot open test_vectors.txt (run py_code/export_fpga.py)\n";
        return 1;
    }

    int n_vec, win;
    f >> n_vec >> win;
    if (win != WIN) {
        std::cerr << "Window length " << win << " in file != WIN " << WIN << "\n";
        return 1;
    }

    static int window[WIN * N_AXES];
    int cm[N_CLASSES][N_CLASSES] = {};
    int agree = 0, hw_correct = 0, py_correct = 0;
    double max_logit_err = 0;

    for (int v = 0; v < n_vec; v++) {
        std::string hash;
        int label, py_pred;
        double py_logits[N_CLASSES];
        f >> hash >> label >> py_pred;
        for (int o = 0; o < N_CLASSES; o++) f >> py_logits[o];
        for (int i = 0; i < WIN * N_AXES; i++) f >> window[i];

        int pred;
        logit_t logits[N_CLASSES];
        imu_snn(window, &pred, logits);

        for (int o = 0; o < N_CLASSES; o++)
            max_logit_err = std::fmax(max_logit_err, std::fabs(logits[o].to_double() - py_logits[o]));
        agree += (pred == py_pred);
        hw_correct += (pred == label);
        py_correct += (py_pred == label);
        cm[label][pred]++;

        if (pred != py_pred)
            std::printf("window %3d: HLS %-8s PyTorch %-8s (true %s)\n", v, CLASS_NAMES[pred],
                        CLASS_NAMES[py_pred], CLASS_NAMES[label]);
    }

    std::printf("\nSNN, %d held-out windows\n", n_vec);
    std::printf("  HLS vs PyTorch prediction agreement: %.1f%%\n", 100.0 * agree / n_vec);
    std::printf("  max |logit HLS - PyTorch|:           %.4f\n", max_logit_err);
    std::printf("  accuracy HLS %.1f%%   PyTorch %.1f%%\n", 100.0 * hw_correct / n_vec,
                100.0 * py_correct / n_vec);
    std::printf("\nHLS confusion matrix (rows = true, cols = predicted)\n%10s", "");
    for (int p = 0; p < N_CLASSES; p++) std::printf("%9s", CLASS_NAMES[p]);
    std::printf("\n");
    for (int g = 0; g < N_CLASSES; g++) {
        std::printf("%10s", CLASS_NAMES[g]);
        for (int p = 0; p < N_CLASSES; p++) std::printf("%9d", cm[g][p]);
        std::printf("\n");
    }

    // csim passes if HLS agrees with PyTorch on at least 95% of windows
    return (agree * 100 >= 95 * n_vec) ? 0 : 1;
}

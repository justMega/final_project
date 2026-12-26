// IMU shape CNN - Vitis HLS kernel (see cnn.h for the architecture).
// Normalization is done here, so the kernel takes the raw (or filtered) BRAM window directly.
#include "cnn.h"

// ============================================================================
// Read the window from memory and z-score it: x = (raw - MEAN) / STD
// ============================================================================
static void load_normalize(const int window[WIN * N_AXES], act_t x[CH0][L1])
{
#pragma HLS INLINE off
    for (int t = 0; t < L1; t++) {
        for (int c = 0; c < CH0; c++) {
#pragma HLS PIPELINE II=1
            ap_int<16> raw = window[t * N_AXES + c];          // low 16 bits = signed sample
            x[c][t] = (act_t)((mean_t(raw) - MEAN[c]) * INV_STD[c]);
        }
    }
}

// ============================================================================
// Conv1d (kernel 5, zero padding 2, stride 1) + ReLU
// One multiplier, one MAC per clock.
// ============================================================================
template <int CI, int CO, int L>
static void conv_relu(const act_t in[CI][L], act_t out[CO][L],
                      const w_t W[CO][CI][KSIZE], const w_t B[CO])
{
#pragma HLS INLINE off
    for (int o = 0; o < CO; o++) {
        for (int t = 0; t < L; t++) {
            acc_t acc = B[o];
            for (int ci = 0; ci < CI; ci++) {
                for (int k = 0; k < KSIZE; k++) {
#pragma HLS PIPELINE II=1
                    int ti = t + k - PAD;
                    act_t v = (ti >= 0 && ti < L) ? in[ci][ti] : act_t(0);
                    acc += v * W[o][ci][k];
                }
            }
            out[o][t] = (acc > 0) ? (act_t)acc : act_t(0);
        }
    }
}

// ============================================================================
// MaxPool1d(4)
// ============================================================================
template <int C, int L>
static void maxpool4(const act_t in[C][L], act_t out[C][L / 4])
{
#pragma HLS INLINE off
    for (int c = 0; c < C; c++) {
        for (int p = 0; p < L / 4; p++) {
#pragma HLS PIPELINE II=2
            act_t m = in[c][4 * p];
            for (int j = 1; j < 4; j++) {
                if (in[c][4 * p + j] > m) m = in[c][4 * p + j];
            }
            out[c][p] = m;
        }
    }
}

// ============================================================================
// Global average pool + Linear(32 -> N_CLASSES) + argmax
// ============================================================================
static int gap_fc_argmax(const act_t in[CH3][L3], logit_t logits[N_CLASSES])
{
#pragma HLS INLINE off
    acc_t g[CH3];

    for (int c = 0; c < CH3; c++) {
        gap_t s = 0;                        // sum of L3 activations: up to 16 x 256, needs > acc_t range
        for (int t = 0; t < L3; t++) {
#pragma HLS PIPELINE II=1
            s += in[c][t];
        }
        g[c] = s >> LOG2_L3;                // mean over L3 samples
    }

    int best = 0;
    acc_t best_v = 0;
    for (int o = 0; o < N_CLASSES; o++) {
        acc_t acc = FC_B[o];
        for (int c = 0; c < CH3; c++) {
#pragma HLS PIPELINE II=1
            acc += g[c] * FC_W[o][c];
        }
        logits[o] = (logit_t)acc;
        if (o == 0 || acc > best_v) {       // strict '>' -> first max wins, like torch.argmax
            best_v = acc;
            best = o;
        }
    }
    return best;
}

// ============================================================================
// Top level
// PS points `window` at the WIN-frame window (BRAM or DDR), starts the core,
// and reads pred + logits over AXI-Lite.
// ============================================================================
void imu_cnn(const int window[WIN * N_AXES], int *pred, logit_t logits[N_CLASSES])
{
#pragma HLS INTERFACE m_axi     port=window offset=slave bundle=gmem depth=1536
#pragma HLS INTERFACE s_axilite port=window bundle=CTRL
#pragma HLS INTERFACE s_axilite port=pred   bundle=CTRL
#pragma HLS INTERFACE s_axilite port=logits bundle=CTRL
#pragma HLS INTERFACE s_axilite port=return bundle=CTRL

    static act_t x [CH0][L1];
    static act_t a1[CH1][L1];
    static act_t p1[CH1][L2];
    static act_t a2[CH2][L2];
    static act_t p2[CH2][L3];
    static act_t a3[CH3][L3];

    load_normalize(window, x);
    conv_relu<CH0, CH1, L1>(x, a1, C1_W, C1_B);
    maxpool4<CH1, L1>(a1, p1);
    conv_relu<CH1, CH2, L2>(p1, a2, C2_W, C2_B);
    maxpool4<CH2, L2>(a2, p2);
    conv_relu<CH2, CH3, L3>(p2, a3, C3_W, C3_B);

    logit_t lg[N_CLASSES];
    *pred = gap_fc_argmax(a3, lg);
    for (int o = 0; o < N_CLASSES; o++) logits[o] = lg[o];
}

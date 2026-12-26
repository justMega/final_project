// IMU shape SNN - Vitis HLS kernel (see snn.h for the architecture).
// No normalization is needed: the delta encoder compares raw differences against
// TH_RAW = threshold * std, which is the same as comparing normalized differences
// against `threshold` (the mean cancels out in a difference).
#include "snn.h"

// ============================================================================
// LIF neuron, identical to snntorch Leaky(reset_mechanism="subtract"), threshold 1
// ============================================================================
static spike_t lif(mem_t cur, mem_t &mem)
{
#pragma HLS INLINE
    bool reset = mem > mem_t(1);                 // delayed reset: uses previous membrane
    mem = mem - (mem >> 4) + cur;                // beta = 15/16
    if (reset) mem -= mem_t(1);
    return (mem > mem_t(1)) ? spike_t(1) : spike_t(0);
}

// ============================================================================
// FC layer with spike inputs: current = bias + sum of weights of the inputs that spiked
// ============================================================================
template <int NI, int NO>
static void fc_spikes(const spike_t in[NI], mem_t cur[NO], const w_t W[NO][NI], const w_t B[NO])
{
#pragma HLS INLINE off
    for (int o = 0; o < NO; o++) {
        mem_t acc = B[o];
        for (int i = 0; i < NI; i++) {
#pragma HLS PIPELINE II=1
            if (in[i]) acc += W[o][i];
        }
        cur[o] = acc;
    }
}

// ============================================================================
// Top level
// PS points `window` at the WIN-frame window (BRAM or DDR), starts the core,
// and reads pred + logits over AXI-Lite.
// ============================================================================
void imu_snn(const int window[WIN * N_AXES], int *pred, logit_t logits[N_CLASSES])
{
#pragma HLS INTERFACE m_axi     port=window offset=slave bundle=gmem depth=1536
#pragma HLS INTERFACE s_axilite port=window bundle=CTRL
#pragma HLS INTERFACE s_axilite port=pred   bundle=CTRL
#pragma HLS INTERFACE s_axilite port=logits bundle=CTRL
#pragma HLS INTERFACE s_axilite port=return bundle=CTRL

    // ---- read the samples we use (every DOWNSAMPLE-th frame) ----
    static ap_int<16> x[T_STEPS][N_AXES];
    for (int t = 0; t < T_STEPS; t++) {
        for (int c = 0; c < N_AXES; c++) {
#pragma HLS PIPELINE II=1
            x[t][c] = window[(t * DOWNSAMPLE) * N_AXES + c];   // low 16 bits = signed sample
        }
    }

    // ---- state ----
    ref_t  ref[N_AXES];
    mem_t  mem1[HIDDEN], mem2[HIDDEN];
    mem3_t mem3[N_CLASSES];
    sum_t  acc[N_CLASSES];
#pragma HLS ARRAY_PARTITION variable=ref  complete
#pragma HLS ARRAY_PARTITION variable=mem3 complete
#pragma HLS ARRAY_PARTITION variable=acc  complete
    for (int c = 0; c < N_AXES; c++) ref[c] = x[0][c];
    for (int h = 0; h < HIDDEN; h++) { mem1[h] = 0; mem2[h] = 0; }
    for (int o = 0; o < N_CLASSES; o++) { mem3[o] = 0; acc[o] = 0; }

    spike_t s_in[N_IN], s1[HIDDEN], s2[HIDDEN];
#pragma HLS ARRAY_PARTITION variable=s_in complete   // encoder writes 2 spikes per clock
    mem_t cur1[HIDDEN], cur2[HIDDEN], cur3[N_CLASSES];

    // ---- one time step per (downsampled) IMU sample ----
    for (int t = 0; t < T_STEPS; t++) {

        // delta encoding: UP spike if signal rose TH above the reference, DOWN if it fell
        for (int c = 0; c < N_AXES; c++) {
#pragma HLS PIPELINE II=1
            ref_t d = ref_t(x[t][c]) - ref[c];
            bool up = d >= TH_RAW[c];
            bool down = d <= -TH_RAW[c];
            if (up) ref[c] += TH_RAW[c];
            if (down) ref[c] -= TH_RAW[c];
            s_in[c] = up;
            s_in[c + N_AXES] = down;
        }

        // hidden layer 1
        fc_spikes<N_IN, HIDDEN>(s_in, cur1, FC1_W, FC1_B);
        for (int h = 0; h < HIDDEN; h++) {
#pragma HLS PIPELINE II=1
            s1[h] = lif(cur1[h], mem1[h]);
        }

        // hidden layer 2
        fc_spikes<HIDDEN, HIDDEN>(s1, cur2, FC2_W, FC2_B);
        for (int h = 0; h < HIDDEN; h++) {
#pragma HLS PIPELINE II=1
            s2[h] = lif(cur2[h], mem2[h]);
        }

        // output: leaky integrator (beta_out = 63/64), summed over time
        fc_spikes<HIDDEN, N_CLASSES>(s2, cur3, FC3_W, FC3_B);
        for (int o = 0; o < N_CLASSES; o++) {
#pragma HLS PIPELINE II=1
            mem3[o] = mem3[o] - (mem3[o] >> 6) + cur3[o];
            acc[o] += mem3[o];
        }
    }

    // ---- logits = mean output membrane, class = argmax ----
    int best = 0;
    sum_t best_v = acc[0];
    for (int o = 0; o < N_CLASSES; o++) {
        logits[o] = (logit_t)(acc[o] >> LOG2_T);
        if (acc[o] > best_v) {                      // strict '>' -> first max wins, like torch.argmax
            best_v = acc[o];
            best = o;
        }
    }
    *pred = best;
}

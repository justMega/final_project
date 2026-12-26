// IMU shape SNN for Vitis HLS - types, sizes and top-level prototype.
// Matches MySNN in py_code/network_snn.ipynb:
//   delta spike encoding (6 channels -> 6 UP + 6 DOWN spikes per time step)
//   -> FC(12->64) LIF -> FC(64->64) LIF -> FC(64->5) leaky integrator (no spikes)
//   -> class = highest summed output membrane
// LIF (snntorch Leaky, reset by subtraction, delayed reset, threshold 1):
//   reset = mem > 1;  mem = beta*mem + I - reset;  spike = mem > 1
//   beta = 15/16 -> mem - (mem >> 4),  beta_out = 63/64 -> mem - (mem >> 6)
// Inputs to every FC layer are spikes, so the network needs NO multipliers:
// a spike just adds a weight.
#ifndef IMU_SNN_H
#define IMU_SNN_H

#include "ap_fixed.h"
#include "ap_int.h"

// Fixed-point types (fractional bits of w_t / ref_t must match py_code/export_fpga.py)
typedef ap_fixed<16, 2>   w_t;      // weights + biases, |w| < 2, 14 frac bits
typedef ap_fixed<32, 22>  ref_t;    // delta-encoder reference/threshold, raw units, 10 frac bits
typedef ap_fixed<24, 8>   mem_t;    // hidden currents + membranes, |mem| < 128 (measured max ~32)
typedef ap_fixed<32, 12>  mem3_t;   // output membrane, |mem3| < 2048 (measured max ~80)
typedef ap_fixed<40, 16>  sum_t;    // output membrane summed over time (measured max ~8000)
typedef ap_fixed<32, 16>  logit_t;  // output logits = sum / T (PS: raw int32 / 65536.0)
typedef ap_uint<1>        spike_t;

#include "fpga_weights.h"   // GENERATED: WIN, N_AXES, N_CLASSES, DOWNSAMPLE, T_STEPS, LOG2_T,
                            //            N_IN, HIDDEN, TH_RAW, FC1_W ... FC3_B

// window: WIN*N_AXES words in BRAM order, word 6*k + c = channel c (Gx Gy Gz Ax Ay Az)
//         of frame k; the low 16 bits are the signed raw sample (raw or filtered).
// pred:   predicted class 0..N_CLASSES-1
// logits: average output membrane per class (same as PyTorch, up to fixed-point rounding)
void imu_snn(const int window[WIN * N_AXES], int *pred, logit_t logits[N_CLASSES]);

#endif

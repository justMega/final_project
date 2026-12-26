// IMU shape CNN for Vitis HLS - types, sizes and top-level prototype.
// Matches MyNetwork in py_code/network_cnn.ipynb:
//   Conv1d(6->8,k5,p2) ReLU MaxPool4 -> Conv1d(8->16,k5,p2) ReLU MaxPool4
//   -> Conv1d(16->32,k5,p2) ReLU -> global average -> Linear(32->5)
#ifndef IMU_CNN_H
#define IMU_CNN_H

#include "ap_fixed.h"
#include "ap_int.h"

// Fixed-point types (fractional bits must match py_code/export_fpga.py)
typedef ap_fixed<16, 2>                  w_t;      // weights + biases, |w| < 2, 14 frac bits
typedef ap_fixed<18, 9, AP_RND, AP_SAT>  act_t;    // activations, |a| < 256 (measured max ~74)
typedef ap_fixed<32, 12>                 acc_t;    // MAC accumulator
typedef ap_fixed<32, 16>                 gap_t;    // global-average sum of L3=16 activations (up to 16 x 256)
typedef ap_fixed<32, 18>                 mean_t;   // normalization mean (raw units), 14 frac bits
typedef ap_ufixed<24, -8>                istd_t;   // normalization 1/std, 32 frac bits
typedef ap_fixed<32, 16>                 logit_t;  // output logits (PS: raw int32 / 65536.0)

#include "fpga_weights.h"   // GENERATED: WIN, N_AXES, N_CLASSES, MEAN, INV_STD, C1_W ... FC_B

// Layer sizes
#define KSIZE 5
#define PAD   2
#define CH0   N_AXES        // 6 input channels
#define CH1   8
#define CH2   16
#define CH3   32
#define L1    WIN           // 256 samples
#define L2    (WIN / 4)     // 64 after first maxpool
#define L3    (WIN / 16)    // 16 after second maxpool
#define LOG2_L3 4           // global average over L3 = 16 samples -> shift by 4

// window: WIN*N_AXES words in BRAM order, word 6*k + c = channel c (Gx Gy Gz Ax Ay Az)
//         of frame k; the low 16 bits are the signed raw sample (raw or filtered).
// pred:   predicted class 0..N_CLASSES-1
// logits: class scores (same as PyTorch logits, up to fixed-point rounding)
void imu_cnn(const int window[WIN * N_AXES], int *pred, logit_t logits[N_CLASSES]);

#endif

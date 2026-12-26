## Chapter 4 — CNN and SNN: models and HLS accelerators  (5:45 – 8:45, ~450 words)

### 4.1 CNN architecture and training  (~35 s)
**On screen:** Architecture slide, left to right with the tensor shape under every block: "input 6 × 256" → "Conv1d 6→8, k=5, pad 2, ReLU" (8 × 256) → "max-pool 4" (8 × 64) → "Conv1d 8→16, k=5, pad 2, ReLU" (16 × 64) → "max-pool 4" (16 × 16) → "Conv1d 16→32, k=5, pad 2, ReLU" (32 × 16) → "global average pool" (32) → "FC 32→5" → class labels. Box on the right: "3,661 parameters · 7.3 kB · 144 k MAC/window". Footer: "cross-entropy · Adam 3e-3 · weight decay 1e-3 · batch 16 · 300 epochs · 3 seeds, best validation accuracy deployed".
**Narration:**
> The CNN is a one-dimensional network over the 6-channel, 256-frame window: three convolutions with kernel 5 and ReLU, with 8, 16 and 32 channels and max-pooling by 4 after the first two, then global average pooling and a 32-to-5 fully connected layer. With 3,661 parameters, 7.3 kB, the weights fit on chip, and 144 thousand MACs per window allow a sequential datapath.

> Of 3 training seeds, the one best on validation is deployed, never one chosen on test.

### 4.2 SNN encoding, neuron model and readout  (~45 s)
**On screen:** SNN slide in three panels. Left: one gyro trace with a staircase reference; green UP ticks where the signal exceeds reference + θ, red DOWN ticks below reference − θ, the reference stepping by θ after each spike; a flat offset segment labelled "constant offset → no spikes"; caption "θ = 0.1 std". Middle: "12 spike inputs (6 UP + 6 DOWN)" → "FC 12→64 + LIF" → "FC 64→64 + LIF" → "FC 64→5 + leaky integrator". Inset: "mem ← mem − mem/16 + I; spike if mem > 1; mem ← mem − 1". Right: "readout β = 1 − 1/64 · class = argmax of membrane summed over T". Footer: "T = 256 = one step per frame · surrogate gradient: fast sigmoid, slope 25 · Adam 3e-3, cosine schedule, batch 128 · 5,317 parameters, 10.6 kB".
**Narration:**
> The SNN sees changes, not values. Its delta encoder keeps a reference for each channel. When the signal rises one threshold above the reference, it sends an UP spike, when it falls one threshold below, a DOWN spike, and the reference then moves one threshold towards the signal. So the 6 channels give 12 spike inputs, and a constant offset like gravity gives no spikes. Two layers of 64 leaky integrate-and-fire neurons follow. Each step a membrane loses one sixteenth, which is a shift and a subtraction in hardware, and a spike subtracts the threshold. There are 256 steps, one per frame.

> The output is 5 leaky integrators that do not spike, and the class with the largest summed membrane wins, because counting output spikes plateaued around 55 % validation accuracy. Training uses surrogate gradients in snnTorch.

### 4.3 Threshold trade-off and spike activity  (~50 s)
**On screen:** Figure 06 full screen, the 0.1 point marked "deployed" and the 0.4 point marked "≈ 25 % fewer spikes, similar accuracy". Caption: "5 thresholds × 3 seeds, validation set (840 windows); error bars = spread over seeds". Then a small table overlay: "test set, per window: input 809 · hidden-1 1,803 · hidden-2 1,058 spikes · event-driven ≈ 13 % of 1.33 M dense synaptic ops · this kernel: dense".
**Figure:** `figures/06_snn_tradeoff.png`
**Narration:**
> The threshold sets how large a change must be before a spike is sent, in standard deviations of each channel. A low threshold gives many spikes and fine detail, a high one fewer spikes. I trained the SNN with five thresholds from 0.05 to 0.8, three seeds each, and compared them on validation data. The spikes per window fall from about 4,300 to about 2,300, but validation accuracy stays between about 85.5 and 88 %, and those differences are about as large as the spread between seeds. So fewer spikes did not cost accuracy: at 0.4 the network uses about a quarter fewer spikes than at the deployed 0.1, with similar accuracy. I had fixed 0.1 before this study and kept it. In this kernel fewer spikes would not save time anyway, because it visits every synapse each step.

### 4.4 HLS datapaths  (~40 s)
**On screen:** Two stacked datapath diagrams. Top, CNN: "AXI read + normalize (x − mean) × 1/std" → "conv1" → "pool" → "conv2" → "pool" → "conv3" → "GAP + FC + argmax", with small BRAM symbols between stages and a tag "inner loop II = 1, 1 multiplier → 1 MAC/clock". Bottom, SNN: "AXI read 256 × 6" → loop box "t = 0…255: encoder → FC 12→64 → LIF → FC 64→64 → LIF → FC 64→5 → integrator" with a tag "add weight if spike, no multipliers". Side table of formats: CNN weights <16,2>, activations <18,9>, accumulators <32,12>; SNN weights <16,2>, membranes <24,8>, spikes 1 bit. Note: "weights = constants inside each IP".
**Narration:**
> In HLS, the CNN is a chain of stages with on-chip buffers. The load stage normalizes with the training statistics, so the kernel accepts raw or filtered integers, and each convolution pipelines its inner loop at II 1 with one multiplier, trading latency for area. Weights, activations and accumulators are 16, 18 and 32-bit fixed point.

> The SNN loops densely over all synapses at each of the 256 time steps, so its latency does not depend on spike activity; a synapse adds its weight only when its input spiked, so no multipliers are needed, and the encoder threshold is stored in raw units, which removes the normalization. Membranes are 24 bit, all state stays on chip, and in both kernels the weights are constants.

### 4.5 Interface and verification  (~35 s)
**On screen:** Interface slide: "BRAM window, 1,536 words" → "AXI4 master" → kernel → "AXI4-Lite: 0x00 ap_ctrl · 0x10 window address · 0x1C prediction · 0x40 logits" → "PS: write address, start, poll done, read result". Row of six IP chips (imu_cnn, imu_cnn_fir, imu_cnn_iir, imu_snn, imu_snn_fir, imu_snn_iir) under "same register map → interchangeable in one DFX partition". Then a results slide: "HW vs PyTorch, same 700 test windows: CNN 100 % · SNN 99.86 % (1 window)"; "fix: GAP sum widened to ap_fixed<32,16>"; "latency: CNN 147,201 cycles = 1.48 ms · SNN 1,378,084 cycles = 13.75 ms · hop 265 ms"; then the real-time budget figure.
**Figure:** `figures/08_realtime_budget.png`
**Narration:**
> Both kernels read the window through an AXI4 master and return prediction and logits over AXI4-Lite, so the PS copies no data and only starts them; all 6 variants share one register map, which makes them interchangeable in one DFX partition.

> Against PyTorch on the 700 test windows, the CNN on the board matches every prediction and the SNN 99.86 %. Verification exposed an overflow in the global-average sum, fixed with a wider type. The CNN takes 1.48 ms and the SNN 13.75 ms, so the sequential schedule fits easily in the 265 ms hop.

**Hand-off:** With both accelerators verified, the next part is the live system that feeds them.

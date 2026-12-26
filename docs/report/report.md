# FPGA-Accelerated Hand-Gesture Recognition Using IMU Data: Comparing CNNs and SNNs

SDU Mini Project 2026 · Board: PYNQ-Z2 (Zynq-7020, xc7z020clg400-1)
Video: [VIDEO LINK] · Code: [CODE LINK]

## 1 Introduction

The task is to classify hand-drawn gestures (circle, square, triangle, left-to-right stroke and idle) from a hand-held IMU, with inference in the programmable logic (PL) of a Zynq-7020. Two networks are compared: a convolutional network (CNN) and a spiking network (SNN), each with raw, FIR-filtered and IIR-filtered input. That gives six configurations, all evaluated on the same held-out recordings. Both networks and both filters run on the board, the live system reports gestures over UART, and the CNN and SNN can be exchanged at runtime with Dynamic Function eXchange (DFX).

## 2 System overview and acquisition

The project builds on assignment one, which read an LSM6DSO32 IMU over SPI in VHDL. The IMU_CTRL state machine configures the sensor for 104 Hz output, ±4 g (0.122 mg/LSB) on the accelerometer and ±250 °/s (8.75 mdps/LSB) on the gyroscope. All six channels are used. An address counter and address control select the output registers to read.

Two changes were made for this project:
- **New-data gate.** The FPGA is much faster than the IMU, so without a check it would read the same sample many times. The gate first reads STATUS_REG (0x1E) and only reads the 12 output bytes once new gyroscope and accelerometer data are flagged.
- **Split BRAM controller.** IMU_LH_combine joins the low and high bytes into six signed 16-bit samples, and a separate writer stores them in BRAM. This left room to insert a filter between the two blocks.

One frame is six 32-bit BRAM words (word index 6k + c, sample in the low 16 bits). The measured frame rate is **98.23 Hz** rather than the nominal 104 Hz. All times in this report use the measured rate.

![Live block design](../video/image/video_script/1797530215029.png)
*Figure 1 – Live block design. Static PL: SPI acquisition, frame gate, IMU_LH_combine, ring buffer, AXI GPIO, PS. Two DFX partitions: `filt_0` (raw/FIR/IIR) and `hier_0` (six network variants behind a DFX decoupler).*

**PS/PL partition.**
- Acquisition, filtering, buffering, normalization and spike encoding, and inference all run in the PL.
- The ARM (PS) only schedules the kernel, applies the gesture rule, sends the UART messages and loads partial bitstreams over PCAP.
- The acquisition chain, the filter partition and the ring-buffer writer run on a divided clock of about 1.894 MHz (125 MHz / 66).
- The kernels and the AXI interconnect run at 100 MHz.
- The true dual-port BRAM is the clock-domain crossing: port B is written on the slow clock, port A is read at 100 MHz.

## 3 Dataset and protocol

**Capture.** A capture button starts a 4 s recording (416 frames at the nominal rate). The recording is sent to the PC over UART, and the system waits for the next press.

**Protocol.**
- The board is held with a fixed grip, and shapes are drawn in a vertical plane with a stiff wrist, from a fixed start point and clockwise. This keeps class signatures consistent across users.
- A shape takes about 1.5–2.5 s to draw. Each recording starts with about 1 s still, so the filter transient settles before the motion.
- Idle has five variants, for example picking the board up and putting it down, an abandoned start, and holding still. These make the idle class realistic.

**Users and recordings.**
- Four users (A–D) recorded on one day in two sessions. In each session every user performed every class 10 times, in random order, giving 20 per class and user.
- A third, freestyle session (5 per shape, no idle) is kept for robustness tests only.
- In total: 480 recordings, 400 cued (80 per class) and 80 freestyle. Only raw data were recorded; the filters are applied afterwards with bit-exact models (Section 4).

**Split and leakage control.**
- User C is the test set (100 recordings, never used for training or model selection), so test accuracy is a new-user result.
- The recordings of users A, B and D are split 60/40 into training and validation, stratified by class.
- All splits are per recording and made before windowing.

**Windowing and normalization.**
- Window: 256 frames (2.61 s), so a complete gesture fits. Hop: 26 frames (265 ms), so a new prediction arrives 3.78 times per second.
- This gives 700 test windows and 840 validation windows. Each window takes its recording's label.
- Per-channel mean and standard deviation are fitted on the training set only.

**Augmentation.** Same random 3-D rotation for gyro and accel (±15°), time stretch 0.8–1.2 (p = 0.5), time shift, scaling and jitter.

## 4 FIR and IIR filters

**Specification.** On the training data, 95 % of the gesture power lies below 8 Hz. The specification is therefore a low-pass with:
- passband 10 Hz (1 dB ripple),
- stopband 20 Hz (40 dB),
- unity DC gain, so the gravity offset is preserved.

Both filters were designed in MATLAB Filter Designer and are causal alternatives placed before normalization, windowing and spike encoding.

| | FIR | IIR |
|---|---|---|
| Design | equiripple, 19 taps, linear phase | elliptic, order 4, 2 biquads (DF-I) |
| Coefficients | Q1.15, normalized to DC gain 1 | Q2.16 |
| Datapath | Vivado FIR Compiler, 6 channels time-multiplexed, rounding + clamp to int16 | Vitis HLS, AXI-Stream, 48-bit accumulation, 26-bit state, round + saturate to int16 |
| State | inside the IP | 6 per-channel state sets in registers, selected by a channel counter, cleared by reset |
| Delay (group delay) | 9 samples = 92 ms | 36 ms at DC, up to 66 ms at 8 Hz |
| Noise 20–52 Hz / gesture band 0.5–8 Hz | −42 dB / within 0.25 dB | −42 dB / within 0.25 dB |
| PL cost (filter partition, post-route) | 130 LUT, 156 FF, 1 DSP | 721 LUT, 2,149 FF, 4 DSP |

Raw path for comparison: 18 LUT and 1 FF.

**Fixed point and stability.**
- The FIR output is clamped rather than wrapped. A fast turn at the gyroscope's full range can make the filter overshoot, and a wrap would flip the sign.
- After quantization the largest IIR pole radius is 0.94, so the IIR is stable.
- Bit-exact Python models of both hardware filters reproduce the hardware output on all 480 recordings. The FIR was additionally checked in an xsim testbench.
- Offline, each recording starts in the steady state of its first sample, and no state is carried across recordings. On the board, the filter state is cleared when the filter partition is swapped.

![Traces](../video/figures/02_traces_raw_fir_iir.png)
*Figure 2 – Same user-C circle, raw / FIR / IIR (bit-exact models). Both filters remove the fast jitter and keep the motion; the FIR lags more.*

![Response](../video/figures/04_filter_response.png)
*Figure 3 – Magnitude and group delay of the deployed fixed-point filters, with the training gesture spectrum shaded.*

**Selected live filter: IIR.**
- It has the same noise attenuation as the FIR with clearly less delay (36–66 ms vs 92 ms).
- Accuracy stays within about 2 points of the other inputs (Section 7).
- Its extra cost of about 700 LUTs is small on a device with 53,200 LUTs.

## 5 Networks and HLS accelerators

### 5.1 Models and training

**CNN.**
- Architecture: three 1-D convolutions (kernel 5, padding 2, ReLU) with 8, 16 and 32 channels, max-pooling by 4 after the first two, global average pooling, and a fully connected layer 32→5.
- Size: 3,661 parameters (7.3 kB). This is small enough to keep all weights on chip and to allow a sequential datapath (144 k MAC per window).
- Training: cross-entropy loss, Adam (lr 3e-3, weight decay 1e-3), batch 16, 300 epochs.

**SNN.**
- **Encoding.** A signed delta encoder keeps a reference per channel. When the signal rises one threshold above the reference it emits an UP spike, when it falls one threshold below it emits a DOWN spike, and the reference then moves one threshold. Six channels therefore give 12 spike inputs, and a constant offset such as gravity produces no spikes. The threshold is 0.1 standard deviations of each channel.
- **Neurons.** Two layers of 64 leaky integrate-and-fire neurons, with β = 1 − 1/16 (a shift and subtract in hardware), threshold 1 and reset by subtraction.
- **Time.** T = 256 steps, one per frame, so the time steps are not extra samples.
- **Readout.** Five non-spiking leaky integrators (β = 1 − 1/64); the class is the largest membrane summed over time. A spike-count readout plateaued at about 55 % validation accuracy, so it was replaced.
- **Training.** Direct training with surrogate gradients (snnTorch, fast sigmoid, slope 25), Adam 3e-3 with a cosine schedule, batch 128, keeping the best validation epoch.

**Protocol for all six configurations.**
- Each configuration is trained with 3 seeds on the identical split.
- The seed with the best validation accuracy is exported. The test set is never used for selection.
- Filtered configurations are trained and evaluated on the bit-exact filter outputs, so training and deployment match.

**Trade-off study.** The SNN was trained with encoder thresholds from 0.05 to 0.8 (3 seeds each, validation set). Spikes per window fall from about 4,300 to 2,300, while validation accuracy stays between 85.5 and 88 %. These differences are about the size of the seed spread. At 0.4 the network uses about a quarter fewer spikes than the deployed 0.1, with similar accuracy. The value 0.1 was fixed before the study.

![SNN trade-off](../video/figures/06_snn_tradeoff.png)
*Figure 4 – SNN encoder threshold vs validation accuracy (mean ± sd, 3 seeds) and spikes per window.*

### 5.2 HLS datapaths and interface

**Interface (identical for all six IPs).**
- An AXI4 master (1,536 words) reads the window directly from the BRAM.
- AXI4-Lite carries control (0x00), the window address (0x10), the prediction (0x1C) and the logits (0x40).
- The PS copies no data; it writes the address, starts the kernel and polls for done.
- Because the register map is identical, all six variants are interchangeable in one DFX partition.

**CNN datapath.**
- Stages with on-chip buffers: load + normalize → conv1 → pool → conv2 → pool → conv3 → global average + FC + argmax.
- Normalization happens in the load stage, so the PS passes raw or filtered integers.
- Each convolution pipelines its inner loop at II = 1 with one multiplier, so one MAC per clock. This is a deliberate area-for-latency choice that fits easily in the 265 ms hop.
- Formats: weights ap_fixed<16,2>, activations <18,9>, accumulators <32,12>.
- Verification found an overflow in the global-average sum, which was fixed by widening it to <32,16>.

**SNN datapath.**
- Each time step runs: encoder → FC 12→64 → LIF → FC 64→64 → LIF → FC 64→5 → integrator.
- A synapse adds its weight only if its input spiked, so the network needs no multipliers.
- The encoder threshold is stored in raw units (threshold × std), so no normalization is needed.
- All neuron state stays on chip; the small arrays are partitioned into registers.
- Formats: membranes <24,8>, spikes 1 bit, output sum <40,16>.
- The loops visit every synapse at every step, so the latency does not depend on spike activity.

**Verification.**
- A Python script replays the test windows over UART and loads each variant's partial bitstream in turn.
- On the identical 700 test windows, the CNN on the board matches PyTorch on 100 % of predictions and the SNN on 99.86 % (one window).
- Board-measured latency from kernel start to done, normalization and encoding included: CNN 147,201 cycles = 1.48 ms, SNN 1,378,084 cycles = 13.75 ms.

## 6 Live system and DFX

**Ring buffer.** Every filtered frame is written into a ring of 512 frames in BRAM. The first 256 frames are written a second time as a mirror, so any 256-frame window is one contiguous range and the kernel reads it in a single burst. A 32-bit frame counter reaches the PS through AXI GPIO.

**PS loop.** Every 26 frames the PS runs the kernel on the newest window and sends a binary message over UART at 921,600 baud. The window message contains:
- sequence number,
- end frame (the timestamp),
- prediction and the 5 logits,
- kernel ticks and PS ticks,
- skipped hops,
- model id, which also identifies the active filter.

**Gesture rule.** Three consecutive equal non-idle windows produce a gesture message (sequence number, end frame, model id, class), followed by a 104-frame refractory period.

**Runtime swaps.** Both partitions are built with RESET_AFTER_RECONFIG.
- **Network swap.** The PS sets the decoupler, loads the partial bitstream (about 975 kB) over PCAP in 7.9 ms and releases the decoupler. The hardware resets the partition at the end of the load, so no software reset is needed. The ring buffer keeps filling during the swap.
- **Filter swap.** The PS holds the ring buffer and the filter in reset, loads the filter partial, releases the reset and waits for 256 new frames. The samples during the swap are deliberately discarded, so no stale filter state reaches a window.
- **Demonstration.** The live demonstration (video) runs IIR + CNN, swaps to IIR + SNN, and swaps back to the CNN.

**Rates and dropped samples.**
- In every live run the frame step between consecutive windows was exactly 26, and no window was skipped (iir_cnn 2,136 windows, iir_snn 356 windows). No samples were dropped.
- Sampling is 98.23 Hz and the prediction rate is 3.78 Hz.
- The PS spends kernel time + 3 µs per window, which uses 0.6 % (CNN) and 5.2 % (SNN) of the 265 ms hop.

**End-to-end response.** The response is measured from motion onset to gesture event by offline replay of the deployed models with bit-exact filters. It includes window filling, hop quantization, filter delay, compute and the UART message. Medians are 755 / 826 / 841 ms for the CNN and 1,113 / 1,368 / 1,241 ms for the SNN (raw / FIR / IIR).

## 7 Results and comparison

All six configurations use the same 700 windows of user C, idle included. SW = mean of 3 seeds; FPGA = deployed seed on the board.

![Accuracy](../video/figures/cmp_accuracy.png)
*Figure 5 – Accuracy of the six configurations, software (3 seeds) vs FPGA, on the test set and the freestyle set.*

| | CNN | SNN |
|---|---|---|
| FPGA test accuracy raw / FIR / IIR | 97.7 / 96.1 / 96.7 % | 88.4 / 87.0 / 86.6 % |
| SW test accuracy (3 seeds) | 95.7 / 96.7 / 93.9 % | 86.3 / 85.8 / 87.4 % |
| Idle recall (FPGA) | 85–92 % | 81–83 % |
| HW–SW prediction agreement | 100 % | 99.86 % |
| Parameters / weight storage | 3,661 / 7.3 kB | 5,317 / 10.6 kB |
| Precision | w <16,2>, act <18,9>, acc <32,12> | w <16,2>, mem <24,8>, spikes 1 bit |
| Input window | 256 frames × 6 ch = 2.61 s | same; T = 256 steps |
| Ops per window | 144 k MAC | 1.33 M synaptic ops dense (event-driven about 13 %) |
| Kernel latency / throughput | 1.48 ms / 678 windows/s | 13.75 ms / 73 windows/s |
| LUT / FF / BRAM36 / DSP (partition, raw) | 2,083 / 2,562 / 8 / 6 | 2,613 / 2,828 / 6.5 / 0 |
| Power / energy per classification (estimate) | about 48 mW / 71 µJ | about 38 mW / 522 µJ |
| Median end-to-end response, IIR | 841 ms | 1,241 ms |

**Measurement conventions.**
- Clock 100 MHz, batch size 1.
- Latency is timed with the PS global timer from kernel start to done. The window is already in BRAM, and normalization and encoding are included. Acquisition, filter and UART are not included.
- Resources are for the reconfigurable partition after routing. The filters are reported separately (Section 4).
- Power is a vectorless Vivado estimate with a 12.5 % toggle rate. It is not measured.

**Errors.**
- The CNN keeps every gesture at 96 % recall or more. Its errors are mostly idle windows taken for a gesture, because some idle variants contain real motion.
- The SNN confuses square and triangle in both directions, and stroke leaks into idle. Because the delta encoder sees only changes, the corner-based shapes are harder to separate.

![Confusion](../video/figures/cmp_confusion_hw.png)
*Figure 6 – FPGA confusion matrices, test set.*

**Filter effect vs model effect.**
- Filtering changes FPGA accuracy by at most about 2 points for either network. A plausible reading is that the CNN can learn its own smoothing, while the SNN loses some spikes on smoothed input.
- The CNN's median response grows by 71 ms (FIR) and 87 ms (IIR). This is close to the filter group delay, so the filter only delays the data.
- The SNN's response grows by 254 ms (FIR) and 127 ms (IIR), far more than the group delay. This is a model effect, most likely because smoothing gives fewer early spikes and the network needs more windows to commit.
- The network hardware is essentially the same for all three inputs (2,069–2,754 LUTs across variants). The filter's own cost is listed in Section 4.

**Energy.** Spike sparsity does not translate into an advantage here. The SNN runs 9× longer at similar estimated power, so it needs about 7× more estimated energy per classification. An event-driven kernel that processes only the about 13 % active synapses would be required to exploit the sparsity.

**Robustness (separate protocol).** The deployed models were tested on transformed user-C recordings.
- **Speed.** Inside the trained range (0.8–1.2) both networks hold. At 1.5× slower the CNN drops to about 84 % and the SNN to 65–73 %.
- **Tilt about x or y by 45°.** Gravity moves between the accelerometer axes. The CNN collapses to 35–44 %, while the SNN keeps 51–73 %, because delta encoding ignores constant offsets.
- **Rotation about z.** Gravity is unchanged, and the CNN is the more robust network (raw CNN 95 % at 45°).
- **Freestyle.** Freestyle drawing from all users is near chance for every configuration (22–28 %, chance 20 %), so the models learned the cued way of drawing.

![Robustness](../video/figures/11_robustness_video.png)
*Figure 7 – Robustness to drawing speed, rotation about x, y and z, and freestyle execution.*

## 8 Conclusion and limitations

**Preferred model.** For the tested setup the CNN is preferable. On the board it is about 9–10 points more accurate and about 9× faster than the SNN, and by the vectorless estimate it needs about 7× less energy per classification. It uses about 500 fewer LUTs than the SNN, but 6 DSP slices.

**Where the SNN has merit.** It uses no DSPs and tolerates tilt better thanks to delta encoding. Its sparse activity would only pay off with an event-driven datapath, which this design does not have.

**Filter.** The IIR is the deployed live filter because it has lower delay than the FIR at equal noise attenuation.

**Limitations.**
- **Freestyle generalization.** Freestyle execution is near chance; more varied recordings from more users are needed.
- **False gesture events.** Idle movements cause false gesture events on 15–35 % of idle recordings in replay, and occasionally a gesture is reported twice. A confidence threshold or a longer confirmation run would reduce this at the cost of response time.
- **Energy.** Energy is estimated, not measured.
- **Scope.** Conclusions are limited to four users with one held-out user.

**Next steps.** Record more varied data, implement an event-driven SNN kernel, and measure power on the board.

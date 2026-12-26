## Chapter 3 — FIR and IIR filters  (3:15 – 5:45, ~370 words)

### 3.1 Specification from the training spectrum  (~25 s)
**On screen:** Slide "Filter specification". Left: averaged power spectrum of the training gestures (6 channels), cumulative power curve with "95 % below 8 Hz" marked. Right: low-pass template: "passband 10 Hz, 1 dB · stopband 20 Hz, 40 dB · DC gain 1 · fs = 98.23 Hz · MATLAB Filter Designer".
**Narration:**
> The training gestures have 95 % of their power below 8 Hz, so I specified a low-pass with a 10 Hz passband at 1 dB, a 20 Hz stopband at 40 dB, and unity DC gain to preserve the gravity offset.

### 3.2 FIR and IIR implementation  (~40 s)
**On screen:** Block diagram of the filter slot between frame gate and ring buffer, two alternatives. FIR: "equiripple, 19 taps, Q1.15, DC gain 1, linear phase → FIR Compiler, 6 channels TDM, 1 DSP → round → saturate to int16". IIR: "elliptic, order 4 → HLS, AXI-Stream, free-running → 2 × DF-I biquad, Q2.16 coefficients, 48-bit accumulator, 26-bit state → round + saturate → int16; 6 per-channel state sets in registers, selected by a channel counter".
**Narration:**
> I designed both filters in MATLAB. The FIR is an equiripple filter with 19 taps and linear phase, so every frequency is delayed by the same amount. It runs on the Vivado FIR Compiler, which handles the 6 sensor channels one after another. The output is rounded to 16 bits and clamped, because a fast turn at the gyroscope's full range could otherwise overflow and flip the sign.

> The IIR is a 4th-order elliptic filter, which meets the same specification with fewer coefficients. I wrote it in HLS as two second-order sections. The coefficients have 16 fractional bits, and the sums are 48 bits wide, so nothing is lost inside the calculation. Each channel keeps its own filter memory in registers, so a reset clears it.

### 3.3 Placement, state and verification  (~25 s)
**On screen:** Slide with the input chain "IMU → frame gate → filter → ring buffer → kernel (normalization / spike encoding)". Below, three items: "state: steady-state start offline, cleared on partition swap, never carried across recordings", "bit-exact vs Python model: 480 / 480 recordings · FIR also in xsim", unit-circle sketch "IIR poles after quantization, max radius 0.94".
**Narration:**
> Both filters are causal and sit before the ring buffer, so everything downstream sees filtered data. Offline, each recording starts in the steady state of its first sample, with no state carried across recordings; on the board, a partition swap clears the state. Bit-exact Python models reproduce the hardware on all 480 recordings, the FIR was also checked in xsim, and the largest quantized IIR pole radius is 0.94, so it is stable.

### 3.4 Raw versus filtered traces  (~20 s)
**On screen:** Full figure (gyro z and accel x of one circle of user C, raw grey, FIR blue, IIR red); then the zoom, with arrows from the raw peak near 1.58 s to the IIR peak and the later FIR peak. Legend of the zoom: "FIR delay 9 samples = 92 ms · IIR 3.6–6.5 samples = 36–66 ms".
**Figure:** `figures/02_traces_raw_fir_iir.png`, then `figures/03_traces_zoom_delay.png`
**Narration:**
> On a circle from user C, both filters remove the high-frequency component and keep the gesture shape. At the motion onset, the FIR lags by a constant 92 ms, the IIR by 36 to 66 ms.

### 3.5 Frequency response and PL cost  (~25 s)
**On screen:** Response figure, magnitude panel first (gesture spectrum shaded green, 10 Hz and 20 Hz / −40 dB markers), then the group-delay panel with 0–8 Hz highlighted; caption "stopband: FIR ≥ 41 dB, IIR ≥ 39 dB · 0.5–8 Hz within 0.25 dB · 20–52 Hz about −42 dB". Then the cost figure: LUT 18 / 130 / 721, FF 1 / 156 / 2,149, DSP 0 / 1 / 4.
**Figure:** `figures/04_filter_response.png`, then `figures/05_filter_cost.png`
**Narration:**
> The deployed stopbands reach 41 dB for the FIR and 39 dB for the IIR; both keep the gesture band within 0.25 dB and attenuate 20 to 52 Hz by about 42 dB. In the filter partition the FIR costs 130 LUTs and 1 DSP, the IIR 721 LUTs and 4 DSPs.

### 3.6 Selection of the live filter  (~15 s)
**On screen:** Slide "Live filter: IIR": "delay 36–66 ms vs 92 ms (FIR)", "same noise attenuation, about 42 dB", "721 of 53,200 LUTs", "test accuracy of raw / FIR / IIR within about 2 points (Chapter 6)".
**Narration:**
> For the live system I selected the IIR: 36 to 66 ms of delay against 92 ms, the same noise attenuation, and logic that is small on this device. The three inputs lie within about 2 points of test accuracy; raw gives the CNN its best score, but a filtered live path is required.

**Hand-off:** With the input path defined, the next stage is the two networks.

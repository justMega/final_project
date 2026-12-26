# Video script: FPGA-Accelerated Hand-Gesture Recognition Using IMU Data: Comparing CNNs and SNNs

---

## Chapter 1 — Task and system overview

### 1.1 Intro

Hello everyone, today I will present the results of my project. The task was to classify hand-drawn gestures from IMU data using both a convolutional and a spiking neural network. Both networks were implemented on an FPGA, and alongside them I also tested the effect that an FIR or an IIR filter has on model performance.

### 1.2 Starting point

As this project was a continuation of assignment one, where we implemented reading IMU data on the FPGA, I will only give you a quick summary of what we did there.

![1797520917628](image/video_script/1797520917628.png)

The communication with the IMU is controlled by the IMU_CTRL state machine, which initializes the IMU to sample at 104 Hz, with a range of ±4 g for the accelerometer and ±250 degrees per second for the gyroscope. The address counter and address control select which registers we read from the IMU, and the BRAM IMU controller combines the lower and higher bytes of the same reading into one number and writes it to the BRAM.

![1797520966110](image/video_script/1797520966110.png)

For this project the major change to the code was the addition of the IMU new data gate. Because the FPGA is much faster than the IMU, it would otherwise read the same data over and over again, so it first reads the status register at address 0x1E and only reads the rest once new gyroscope and accelerometer readings are flagged. Alongside this, I split the BRAM IMU controller into two parts: the first one only combines the lower and higher part of each reading into one number, and the second one saves it into BRAM. This was done in anticipation of adding a filter between these two blocks. After checking that the system still worked, I started planning the data capture.

## Chapter 2 — Making the dataset

### 2.1 Capturing data

I already had a continuous stream from the IMU through the FPGA and the PS to the PC over UART, but I needed to cut it into separate, labelled recordings. For that, I added a capture button and adjusted the BRAM IMU controller so that it only starts recording once the capture button is pressed, records 4 seconds of data, sends it to the PC, and then waits for the button to be pressed again.

### 2.2 Grip and recording protocol

To make the data consistent and learnable, I devised a recording protocol. The board is held in the hand with a fixed grip, as shown in the picture. Shapes are drawn in a vertical plane with a stiff wrist, from a fixed start point and clockwise, to keep the class signatures consistent between users. After some experimenting, I concluded that it takes about 1.5 to 2.5 seconds to draw a shape. So I settled on a 4-second capture window with about 1 second of still lead-in, so that the filter transient dies out before the motion starts, and some idle time at the end. To classify idle correctly, I captured several variants, such as picking the board up and putting it down, abandoning a shape halfway, and simply holding the board still.

### 2.3 Users, counts and split

After settling on the recording protocol, I invited 3 volunteers to record the data along with myself, so four users, A to D. We recorded on one day in two sessions, so any drift over the day is spread over users and classes. In each session every user performed every class 10 times, so 20 times in total, and to prevent users from getting too good at drawing one shape, the classes were alternated in a random order. At the end, each user performed a third session where they could draw the shapes however they liked, 5 times per shape. This gives us 400 cued recordings, 80 per class, and 80 freestyle recordings. We only recorded unfiltered data, because the filtering for training is applied afterwards.

I decided to use all recordings of one user, user C, as the test set, so the test accuracy is a new-user result. The recordings of users A, B and D were split 60/40 into a training and a validation set. The split is done per recording, before windowing, so no recording appears in two sets.

### 2.4 Windowing, normalization and augmentation

Because the dataset is still small, I used windowing and data augmentation. I decided on a window of 256 frames with a hop of 26 frames. The window is about 2.61 seconds long, so a complete gesture fits inside one window, and the hop gives a new prediction about every 265 ms.

The normalization uses the mean and standard deviation of the training data only. For data augmentation I added random noise jitter, random scaling, time shifts, time stretches from 80 % to 120 %, and rotations of up to 15 degrees.

---

## Chapter 3 — FIR and IIR filters

### 3.1 Specification from the training spectrum

Once I had the recorded data, I could start analyzing it to design the filters. The training gestures have 95 % of their power below 8 Hz, so I specified a low-pass filter with a 10 Hz passband at 1 dB, a 20 Hz stopband at 40 dB, and unity DC gain to preserve the gravity offset.

### 3.2 FIR and IIR implementation

I designed both filters in MATLAB. The FIR is an equiripple filter with 19 taps and linear phase, so every frequency is delayed by the same amount. It runs on the Vivado FIR Compiler, which handles the 6 sensor channels one after another. The output is rounded to 16 bits and clamped, because a fast turn at the gyroscope's full range could otherwise overflow and flip the sign.

The IIR is a 4th-order elliptic filter, which meets the same specification with fewer coefficients. I wrote it in HLS as two second-order sections. The coefficients have 16 fractional bits, and the sums are 48 bits wide, so nothing is lost inside the calculation. Each channel keeps its own filter memory in registers, so a reset clears it. After quantization the largest pole radius is 0.94, so the filter is stable.

### 3.3 Filter testing

After implementing the filters on the FPGA, I also implemented them in Python, in order to filter the recorded data. To make sure that the outputs were the same, I tested the output of each Python filter against its Vivado or HLS counterpart, and they match bit for bit on all 480 recordings. After making sure that the filters were the same, I saved the filtered data for training.

### 3.4 Raw versus filtered data and the live filter

![Raw, FIR and IIR traces](figures/02_traces_raw_fir_iir.png)

Here is one circle recording of user C: raw in grey, FIR in blue, IIR in red. Both filters remove the fast jitter, keep the shape, and reduce the noise above 20 Hz by about 42 dB, but the FIR delays the signal by 92 ms and the IIR by only 36 to 66 ms.

![Filter cost](figures/05_filter_cost.png)

The FIR uses 130 LUTs and 1 DSP, the IIR 721 LUTs and 4 DSPs, which is still very little on this chip. I chose the IIR for the live system because it has less delay at the same noise reduction, and the accuracy stays within about 2 points.

---

## Chapter 4 — CNN and SNN models and HLS accelerators

### 4.1 CNN architecture and training

Now that I had all the data, I started designing both networks. I started with the CNN and settled on the following design: a one-dimensional network over the 6-channel, 256-frame window, with three convolutions with a kernel size of 5 and ReLU, with 8, 16 and 32 channels, max-pooling by 4 after the first two, then global average pooling, and lastly a fully connected layer to the 5 classes. The model ended up with 3,661 parameters.

### 4.2 SNN encoding, neuron model and readout

The SNN sees changes, not values. Its delta encoder keeps a reference for each channel. When the signal rises one threshold above the reference, it sends an UP spike, when it falls one threshold below, a DOWN spike, and the reference then moves one threshold towards the signal. So the 6 channels give 12 spike inputs, and a constant offset like gravity gives no spikes. Two layers of 64 leaky integrate-and-fire neurons follow. Each step a membrane loses one sixteenth, which is a shift and a subtraction in hardware, and a spike subtracts the threshold. There are 256 steps, one per frame. The output is 5 leaky integrators that do not spike, and the class with the largest summed membrane wins.

The threshold sets how large a change must be before a spike is sent, in standard deviations of each channel. A low threshold gives many spikes and fine detail, a high one fewer spikes. I trained the SNN with five thresholds from 0.05 to 0.8, three seeds each, and compared them on validation data. The spikes per window fall from about 4,300 to about 2,300, but validation accuracy stays between about 85.5 and 88 %, and those differences are about as large as the spread between seeds. So fewer spikes did not cost accuracy: at 0.4 the network uses about a quarter fewer spikes than at the deployed 0.1, with similar accuracy.

![SNN threshold trade-off](figures/06_snn_tradeoff.png)

### 4.3 Interface and verification

Once I had settled on both model architectures, I trained each model on raw, FIR-filtered and IIR-filtered data. I trained each model 3 times, to get a better idea of how the models generalize, then picked the one with the best validation accuracy, never using the test set, and exported its weights to the HLS implementation. Both kernels read the window through an AXI4 master and return the prediction and logits over AXI4-Lite, so the PS copies no data and only starts them, and all 6 variants share one register map. To make testing the models on the FPGA easier, I implemented model swapping using DFX. Then I wrote a Python script that splits my recorded data into the same windows as the ones used in training, sends them to the FPGA over UART and compares the outputs. Once it is done with one model, it sends the next model's partial bitstream and tests the rest.

Against PyTorch on the 700 test windows, the CNN on the board matches every prediction, and the SNN matches 99.86 %.

### 4.4 Evaluation protocol and accuracy

All six configurations were tested on the same 700 windows of user C, idle included.

On the FPGA, the CNN reaches 97.7, 96.1 and 96.7 % for raw, FIR and IIR, and the SNN 88.4, 87.0 and 86.6 %. As we can see, both models stay close to chance level, 22 to 28 % where chance is 20 %, when tested on the freestyle movements.

![1797528038461](image/video_script/1797528038461.png)

### 4.5 Per-class errors

The CNN keeps every gesture at 96 % recall or more; its errors are mostly idle windows taken for a gesture, because some idle variants contain real motion. The SNN confuses square and triangle both ways, and stroke leaks into idle: the delta encoder only sees changes, so the corner shapes are harder to separate.

![1797528023082](image/video_script/1797528023082.png)

---

## Chapter 5 — Live system and demonstration

### 5.1 Live dataflow

I adapted the data capture for live data by adding a BRAM ring writer. Each filtered frame goes into a 512-frame ring buffer in block RAM with a 256-frame mirror of its first half, so every window is one contiguous range, read in a single burst. A frame counter reaches the PS through AXI GPIO. The live version keeps the DFX partition for swapping the models, and I also added the ability to swap between the raw, FIR and IIR filter using a separate DFX partition.

![1797530215029](image/video_script/1797530215029.png)

### 5.2 PS control loop and UART protocol

Every 26 frames, the PS starts the kernel on the newest window and sends a binary window message over UART at 921,600 baud, with the fields shown. Three consecutive equal non-idle windows produce a gesture message with the model and class, followed by a 104-frame refractory period.

*On screen only (not read aloud):*

**Window message:** tag `'w'`, one per window, 43 bytes after the tag:

| field       | type     | meaning                                                                      |
| ----------- | -------- | ---------------------------------------------------------------------------- |
| seq         | u32      | window sequence number                                                       |
| frame_end   | u32      | frame counter at the end of the window; this is the timestamp, in IMU frames |
| pred        | u32      | predicted class (0–4: circle, square, triangle, stroke, idle)               |
| logits[5]   | 5 × i32 | the five class scores from the kernel                                        |
| infer_ticks | u32      | kernel time, from start to ap_done (global timer ticks)                      |
| total_ticks | u32      | PS time, from seeing the new frame to the result being ready (before UART)   |
| skipped     | u16      | hops dropped because the PS fell behind (always 0 in all runs)               |
| model       | u8       | model id 0–5: raw_cnn, fir_cnn, iir_cnn, raw_snn, fir_snn, iir_snn          |

**Gesture message:** tag `'g'`, 10 bytes after the tag:

| field     | type | meaning                 |
| --------- | ---- | ----------------------- |
| gseq      | u32  | gesture sequence number |
| frame_end | u32  | timestamp, in frames    |
| model     | u8   | model id                |
| gesture   | u8   | the gesture class       |

### 5.3 Runtime reconfiguration

A network swap sets the decoupler, loads the partial bitstream over PCAP in 7.9 ms and releases the decoupler; the partition is reset by hardware at the end of the load, so the kernel needs no software reset. A filter swap instead holds the ring buffer and filter in reset during the load, discards those samples and waits for 256 new frames, so no stale filter state reaches a window.

### 5.4 Demonstration: IIR filter with CNN

This run uses the IIR and the CNN. Each window line shows the class, the confidence, which the PC computes from the logits, and a kernel time of 1.48 ms, and a gesture line appears once three windows agree.

### 5.5 Swap to the SNN and back

After the swap to the SNN, the kernel time is 13.75 ms and the events carry its model identifier; swapping back restores the CNN.

### 5.6 No dropped samples

In every run the frame step between windows was always exactly 26 and no window was skipped, so no samples were dropped. The IMU samples at 98.23 Hz, and the system makes a new prediction every 265 ms.

---

## Chapter 6 — Results and comparison

### 6.1 Hardware cost

Measured from kernel start to done, with normalization and spike encoding included, the CNN needs 1.48 ms per window and the SNN 13.75 ms. The CNN uses 2,083 LUTs and 6 DSPs, the SNN 2,613 LUTs and no DSPs, since spikes only gate additions.

The vectorless power estimate, about 48 and 38 mW, gives an estimated 71 against 522 µJ per classification, because the SNN runs 9 times longer at similar power.

### 6.2 Filter effect versus model effect

Filtering changes accuracy by at most about 2 points. I think this is because the CNN is able to learn some sort of filter itself, given enough parameters, and the SNN probably prefers spikier data for better activations. The CNN response grows by 71 ms with the FIR and 87 ms with the IIR, close to the group delay, so the filter only delays the data. The SNN shifts by 254 and 127 ms, which is a model effect: most likely, smoothing gives fewer early spikes, so the network needs more windows to commit.

### 6.3 Robustness (separate protocol)

Robustness was tested separately, on transformed user-C recordings. At 1.5 times slower the CNN falls to about 84 % and the SNN to 65 to 73 %. A 45 degree tilt about x or y shifts gravity between the accelerometer axes: the CNN drops to 35 to 44 %, while the SNN keeps 51 to 73 %, because delta encoding ignores constant offsets. About z, where gravity is unchanged, the raw CNN keeps 95 %.

![1797528411449](image/video_script/1797528411449.png)

---

## Chapter 7 — Conclusion and limitations

### 7.1 Preferred model for this setup

For this tested setup I prefer the CNN: on the board it is about 9 to 10 points more accurate, about 9 times faster, uses fewer LUTs and, by the vectorless estimate, needs about 7 times less energy per classification, at the cost of 6 DSP slices. The SNN, on the other hand, needs no DSPs and, because of the delta encoding, tolerates a tilted hand better. The IIR remains the live filter because of its lower delay at equal noise attenuation.

### 7.2 Limitations and next steps

I have shown that both models work when the movement is performed as specified in the protocol. To improve freestyle recognition, I would need to record a lot more data from many more users, which is possible but would take a lot of time and resources. Idle movements still sometimes trigger a false gesture, which a confidence threshold or a longer confirmation run could reduce. Finally, the power and energy numbers are tool estimates, not measurements.

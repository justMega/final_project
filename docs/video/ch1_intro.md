## Chapter 1 — Task and system overview  (0:00 – 1:00, ~155 words)

### 1.1 Task and research question  (~25 s)
**On screen:** Title slide: "FPGA-Accelerated Hand-Gesture Recognition Using IMU Data: Comparing CNNs and SNNs", SDU Mini Project 2026. It is replaced by a slide in three parts. Left: the five classes as small outline sketches with labels: circle, square, triangle (each drawn clockwise from a marked start point), stroke (left-to-right arrow), idle. Middle: the research question as one line, "CNN vs SNN in the Zynq PL: accuracy, latency, resources, energy (estimate)". Right: a 2 × 3 grid with rows CNN and SNN and columns raw, FIR and IIR, labelled "6 configurations, same data split".
**Narration:**
> The task is to classify hand-drawn gestures from inertial data in the programmable logic of a Zynq-7020. The five classes are circle, square, triangle, a left-to-right stroke, and idle.

> The research question is how a CNN and an SNN compare in accuracy, latency, resources and estimated energy, and how raw, FIR- or IIR-filtered input changes that comparison: six configurations.

### 1.2 System architecture  (~27 s)
**On screen:** System block diagram, titled "PYNQ-Z2, Zynq-7020 (xc7z020clg400-1)". A horizontal dashed line separates the PL (lower, large) from the PS (upper).
- PL, static region (grey fill), left to right: "LSM6DSO32 (3-axis accel ±4 g, 3-axis gyro ±250 dps)" outside the chip, connected by "SPI" to "CTRL: SPI master + frame gate (STATUS_REG 0x1E)" → "IMU_LH_combine: 6 × int16 per frame". These blocks sit in a shaded clock-domain box labelled "IMU clock, about 1.894 MHz (125 MHz / 66), asynchronous to 100 MHz".
- PL, reconfigurable partition `filt_0` (dashed orange outline, label "RP 1: raw | FIR | IIR"), inside the same IMU clock box, between IMU_LH_combine and the ring buffer.
- PL, static region, still inside the IMU clock box: "Ring buffer writer → port B of a true dual-port BRAM: 512 frames + 256-frame mirror" and a 32-bit "frame_count" exposed through "AXI GPIO". The BRAM straddles the edge of the clock box: port A, in the 100 MHz domain, is read by the AXI BRAM controller (PS) and by the kernel. Label the BRAM "clock-domain crossing = dual-port BRAM".
- PL, reconfigurable partition `hier_0` (dashed blue outline, label "RP 2: 6 network variants, CNN or SNN × raw/FIR/IIR"), 100 MHz. Arrow from the BRAM into it labelled "AXI4 master: 256-frame window"; arrow from it up to the PS labelled "AXI4-Lite: start, window address, prediction, 5 logits". A "DFX decoupler" box sits on its AXI boundary.
- PS (ARM Cortex-A9, bare metal): three boxes "poll frame_count, start kernel every 26 frames", "gesture rule", "PCAP: partial bitstreams for RP 1 and RP 2". Arrow from the PS to the right edge: "UART 921,600 baud → PC logger".
- Legend at the bottom: grey = static, dashed = reconfigurable partition, shaded = IMU clock domain, white = 100 MHz.
**Narration:**
> On the PYNQ-Z2, static logic reads the LSM6DSO32 over SPI and passes each frame through the first reconfigurable partition, the filter, into a dual-port BRAM ring buffer, which is also the crossing from the sensor clock to 100 MHz. The second partition holds the network accelerator, which reads 256-frame windows from that buffer over AXI. The ARM core schedules the kernel, applies the gesture rule, reports over UART and reconfigures both partitions at runtime.

### 1.3 Order of the presentation  (~8 s)
**On screen:** The same block diagram, dimmed, with numbered tags placed on it: 2 on the sensor and SPI blocks, 3 on `filt_0`, 4 on `hier_0`, 5 on the PS loop and UART, 6 on the 2 × 3 configuration grid shown as an inset, 7 as a final "Conclusion" tag.
**Narration:**
> The presentation follows the data path: sensor and dataset, filters, accelerators, live demonstration, comparison and conclusions.

**Hand-off:** I begin with the acquisition chain.

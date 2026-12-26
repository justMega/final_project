## Chapter 5 — Live system and demonstration  (8:45 – 11:30, ~300 words plus footage)

### 5.1 Live dataflow  (~18 s)
**On screen:** Block diagram slide, left to right. Shaded box "IMU clock domain, about 1.894 MHz": IMU → SPI master + frame gate (STATUS_REG) → dashed DFX box `filt_0` (raw | FIR | IIR, IIR highlighted) → ring-buffer writer → port B of the BRAM, drawn as a strip of 512 frames (word 6k + c) followed by a hatched 256-frame "mirror" region with an arrow from frames 0–255 labelled "written twice" → 32-bit `frame_count` → AXI GPIO channel 1. A second GPIO line, channel 2, labelled "swap bit: ring + filter held in reset", points back to the ring buffer. White 100 MHz region on the right: BRAM port A; dashed DFX box `hier_0` (6 network variants, `iir_cnn` highlighted) with an AXI4 master arrow reading one highlighted 256-frame block from the ring ("one burst, no wrap-around"), and an AXI4-Lite arrow to the PS. Between `hier_0` and the AXI interconnect, a thin bar labelled "DFX decoupler".
**Narration:**
> Each filtered frame goes into a 512-frame ring buffer in block RAM with a 256-frame mirror of its first half, so every window is one contiguous range, read in a single burst. A frame counter reaches the PS through AXI GPIO.

### 5.2 PS control loop and UART protocol  (~20 s)
**On screen:** Flow chart of the PS loop: "read frame_count (until two reads agree)" → decision "≥ next target?" (no: loop back) → "start address = (frame_count − 256) mod 512; write address, start kernel, poll done; read prediction + 5 logits" → "send window message" → decision "same non-idle class 3 windows in a row and ≥ 104 frames since last event?" → yes: "send gesture message" → "target += 26". To the right, two message boxes. Window message `w`: sequence number · end frame · prediction · logits[5] · kernel ticks · PS ticks · skipped hops · model id. Gesture message `g`: gesture sequence number · end frame · model id · gesture class. Footer: "UART 921,600 baud, binary, little endian; the PC converts end frame to time with 98.23 Hz and logits to confidence".
**Narration:**
> Every 26 frames, the PS starts the kernel on the newest window and sends a binary window message over UART at 921,600 baud, with the fields shown. Three consecutive equal non-idle windows produce a gesture message with model and class, followed by a 104-frame refractory period.

### 5.3 Runtime reconfiguration  (~25 s)
**On screen:** Two timelines side by side. Left, "network swap (`hier_0`)": decoupler = 1 → PCAP partial, 7.9 ms, about 975 kB → end of load: partition reset by hardware (RESET_AFTER_RECONFIG) → decoupler = 0 → next kernel start. Right, "filter swap (`filt_0`)": swap bit = 1 (ring buffer and filter held in reset) → PCAP partial → swap bit = 0 → frame_count restarts at 0 → first window at frame_count = 256 (2.61 s); the samples during the load are drawn greyed out with the label "discarded". Small note under both: "static PL is not reconfigured · both partitions: RESET_AFTER_RECONFIG".
**Narration:**
> A network swap sets the decoupler, loads the partial bitstream over PCAP in 7.9 ms and releases the decoupler; the partition is reset by hardware at the end of the load, so the kernel needs no software reset. A filter swap instead holds the ring buffer and filter in reset during the load, discards those samples and waits for 256 new frames, so no stale filter state reaches a window.

### 5.4 Demonstration: IIR filter with CNN  (~40 s, mostly footage)
**On screen:** Split screen. Left: camera on the hand holding the IMU board (no face). Right: terminal with the "loaded … PCAP … ms" lines, then scrolling window lines (`#  seq  t=… s  class  confidence  kernel 1.48 ms  PS … ms`) and `>>> GESTURE n: … (iir_cnn)` lines. I draw circle, square, triangle and stroke, pausing until each GESTURE line appears, then make idle movements (put the board down, pick it up, small wobble) for about 5 s. Zoom on the first GESTURE line for one second.
**Narration:**
> This run uses the IIR and the CNN: each window line shows class, confidence and a kernel time of 1.48 ms, and a gesture line appears once three windows agree.

### 5.5 Swap to the SNN and back  (~25 s, mostly footage)
**On screen:** Terminal: Ctrl+C with the run summary, restart with the SNN; "loaded … PCAP 7.9 ms" lines kept visible, upload time cut. Same split screen: window lines now show `kernel 13.75 ms`, GESTURE lines end in `(iir_snn)`. Same four shapes plus idle. Then Ctrl+C, restart with the CNN, one circle, `>>> GESTURE 0: CIRCLE … (iir_cnn)`.
**Narration:**
> After the swap to the SNN, the kernel time is 13.75 ms and the events carry its model identifier; swapping back restores the CNN.

### 5.6 Evidence: sampling, rates and latency  (~27 s)
**On screen:** First the summary printed after Ctrl+C ("frame step always 26: True", "PS-skipped windows: 0", "sample rate: … Hz"). Then the CNN timeline figure, then the SNN timeline figure. Then a latency-chain bar, left to right: "window filling, 256 frames = 2.61 s, new window every 265 ms" · "3 equal windows in a row" · "IIR group delay 36–66 ms" · "kernel 1.48 ms (CNN) / 13.75 ms (SNN)" · "PS bookkeeping 3 µs" · "UART: one binary message, 921,600 baud". Under it, a box: "median motion onset → gesture event, offline replay of the deployed models: CNN 841 ms, SNN 1,241 ms (IIR)". Corner caption: "sampling 98.23 Hz, predictions 3.78 Hz".
**Figure:** `figures/09_live_timeline_iir_cnn.png`, then `figures/09_live_timeline_iir_snn.png`
**Narration:**
> The end frame always advanced by exactly 26 with no skipped hop, so no samples were dropped; sampling runs at 98.23 Hz and prediction at 3.78 Hz. In offline replay, the median from motion onset to gesture event, including window filling and the three-window rule, is 841 ms for the CNN and 1,241 ms for the SNN.

### 5.7 Observed limitations  (~10 s)
**On screen:** Crop of the CNN timeline figure with two marked spots: a gesture event during idle movement, and a run of gesture windows interrupted by one different window, followed by a second event. Caption: "false events on idle recordings: 15–35 % (replay)".
**Narration:**
> In replay, 15 to 35 % of idle recordings give a false event, and one odd window can split a run into a double report.

**Hand-off:** With the live system shown, the next part is the quantitative comparison.

**Recording checklist:**
- Before filming: close every serial terminal (only one program can open the COM port); check the COM port number in Device Manager and replace `COM5` if needed. The partial bitstreams are read from `vivado_live/bitstreams` (`nn_<filter>_<net>.bin`, `filt_<filter>.bin`).
- Program the board (from `vitis_part\imu_live_src`): `C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat run_on_board.tcl`. This loads the full bitstream and starts `imu_live_app`.
- Run 1, IIR + CNN (from `py_code`): `.venv/Scripts/python.exe fpga_live.py --port COM5 --filter iir --net cnn`. Wait for the first window line (about 2.6 s after "live:"). Draw circle, square, triangle, stroke, pausing until each GESTURE line appears, then about 5 s of idle movements (put down, pick up, wobble). Stop with Ctrl+C and keep the summary on screen.
- Run 2, swap to SNN: `.venv/Scripts/python.exe fpga_live.py --port COM5 --filter iir --net snn`. Same four shapes plus idle, then Ctrl+C.
- Run 3, swap back to CNN: `.venv/Scripts/python.exe fpga_live.py --port COM5 --filter iir --net cnn`, one or two shapes, Ctrl+C.
- Each CNN → SNN → CNN step is a new run; each run sends the network partial (slot `hier_0`, with decoupler) and then the filter partial (slot `filt_0`, swap bit). The filter load resets the ring, so the first result comes about 2.6 s later. Do not use `--no-load` for the swaps (it keeps the old network).
- Film: phone camera on the hand and board (no face), synced with a screen recording of the terminal; record both continuously and cut later. Cut the upload time of the partials; keep the "loaded … PCAP … ms" lines visible.
- Capture on screen: the "loaded … PCAP" lines, a few window lines (seq, t, class, confidence, kernel ms, PS ms), every `>>> GESTURE` line with the model id, and the summary ("frame step always 26: True", "PS-skipped windows: 0", "sample rate").
- Keep the logs: `py_code/results/fpga_live/iir_cnn_<time>_windows.csv` / `_gestures.csv` and `iir_snn_<time>_windows.csv` / `_gestures.csv` from each run.
- If a shape is missed, a false event occurs on idle, or a gesture is reported twice, keep it in the footage; the narration covers it.

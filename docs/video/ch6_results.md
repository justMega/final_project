## Chapter 6 — Results and comparison  (11:30 – 14:00, ~370 words)

### 6.1 Evaluation protocol and accuracy  (~28 s)
**On screen:** Slide "Evaluation protocol": 700 windows of user C (unseen, idle included), identical for all 6 configs · SW = mean ± std of 3 seeds · FPGA = best-validation seed · hyperparameters chosen on validation only. Then the left panel of the accuracy figure (bars = software, diamonds = board), with a caption box "HW/SW prediction agreement: CNN 100 %, SNN 99.86 % (1 of 700 windows)".
**Figure:** `figures/cmp_accuracy.png` (left panel)
**Narration:**
> All six configurations were tested on the same 700 windows of user C, idle included; software values are the mean of 3 seeds, and the board runs the best-validation seed.

> On the FPGA, the CNN reaches 97.7, 96.1 and 96.7 % for raw, FIR and IIR, and the SNN 88.4, 87.0 and 86.6 %.

### 6.2 Per-class errors  (~22 s)
**On screen:** The six FPGA confusion matrices. CNN row: box around the idle row (idle predicted as circle or triangle, and square with the FIR). SNN row: boxes around the square/triangle cells (12–27 windows each) and the stroke → idle cells (6–21). Side table with per-class recall: CNN gestures ≥ 96 %, idle 85–92 %; SNN circle ≥ 96 %, idle 81–83 %.
**Figure:** `figures/cmp_confusion_hw.png`
**Narration:**
> The CNN keeps every gesture at 96 % recall or more; its errors are mostly idle windows taken for a gesture, because some idle variants contain real motion. The SNN confuses square and triangle both ways, and stroke leaks into idle: the delta encoder only sees changes, so the corner shapes are harder to separate.

### 6.3 Hardware cost  (~38 s)
**On screen:** The five-panel CNN vs SNN chart (raw input, 100 MHz, batch 1); the energy panel carries the label "vectorless Vivado estimate, slot only". Next to it a table: latency 1.48 / 13.75 ms (kernel start → done, normalization and encoding included) · throughput 678 / 73 windows/s · margin vs 265 ms hop 179× / 19× · LUT/FF/BRAM36/DSP 2,083/2,562/8/6 vs 2,613/2,828/6.5/0 · ops 144 k MAC vs 1.33 M dense synaptic ops (event-driven about 13 %) · power about 48 / 38 mW · energy about 71 / 522 µJ.
**Figure:** `figures/07_cnn_vs_snn_bars.png`
**Narration:**
> Measured from kernel start to done, with normalization and spike encoding included, the CNN needs 1.48 ms per window and the SNN 13.75 ms, 179 and 19 times inside the 265 ms hop. The CNN uses 2,083 LUTs and 6 DSPs, the SNN 2,613 LUTs and no DSP, since spikes only gate additions.

> Against 144 thousand multiply-accumulates, the SNN kernel performs 1.33 million dense synaptic operations, of which an event-driven design would need 13 %. The vectorless power estimate, about 48 and 38 mW, gives an estimated 71 against 522 µJ per classification, because the SNN runs 9 times longer at similar power.

### 6.4 Filter effect versus model effect  (~30 s)
**On screen:** The filter-effect figure. Left: accuracy per filter. Right: median end-to-end response, annotated CNN "+71 / +87 ms ≈ group delay 92 / 36–66 ms", SNN "+254 / +127 ms ≫ group delay". Caption: "same network architecture for raw / FIR / IIR (only weights and normalization differ) · filter slot: FIR 130 LUT, 1 DSP · IIR 721 LUT, 4 DSP".
**Figure:** `figures/10_filter_effect.png`
**Narration:**
> Filtering changes accuracy by at most about 2 points. The CNN response grows by 71 ms with the FIR and 87 ms with the IIR, close to the group delay, so the filter only delays the data. The SNN shifts by 254 and 127 ms, a model effect: smoothing gives fewer early spikes, so the network needs more windows to commit. The filter itself adds 130 LUTs for the FIR and 721 for the IIR.

### 6.5 Robustness (separate protocol)  (~32 s)
**On screen:** Header "Robustness: separate protocol, transformed user-C recordings; freestyle from users A–D". The robustness figure, panel by panel: speed, rotation about x, y, z (grey = trained range), then the freestyle bars against the dashed 20 % chance line.
**Figure:** `figures/11_robustness_video.png`
**Narration:**
> Robustness was tested separately, on transformed user-C recordings. At 1.5 times slower the CNN falls to about 84 % and the SNN to 65 to 73 %. A 45 degree tilt about x or y shifts gravity between the accelerometer axes: the CNN drops to 35 to 44 %, while the SNN keeps 51 to 73 %, because delta encoding ignores constant offsets. About z, where gravity is unchanged, the raw CNN keeps 95 %.

> Freestyle drawing stays near chance, at 22 to 28 %.

**Hand-off:** These results determine the model and filter choice in the conclusion.

## Chapter 2 — Sensor, acquisition and dataset  (1:00 – 3:15, ~335 words)

### 2.1 Sensor and acquisition in the PL  (~40 s)
**On screen:** Slide with the acquisition chain as a block diagram: "LSM6DSO32 → SPI master (CTRL, one-time configuration) → frame gate (polls STATUS_REG 0x1E, reads 12 bytes on new data) → IMU_LH_combine (6 × signed 16 bit) → BRAM". Below it the frame format: one frame = 6 consecutive 32-bit words, sample in bits 15..0, word index 6k + c, channel order gyro x/y/z, accel x/y/z. Side box: "Accel ±4 g, 0.122 mg/LSB · Gyro ±250 dps, 8.75 mdps/LSB · ODR nominal 104 Hz, measured 98.23 Hz".
**Narration:**
> The IMU is an LSM6DSO32 with all 6 channels in use: accelerometer at ±4 g and gyroscope at ±250 dps, which cover hand motion at fine resolution.

> My own VHDL in the static PL configures it over SPI once; a frame gate then polls STATUS_REG and reads the 12 output bytes only when new data is flagged, so each sample is read exactly once. Each frame of 6 signed 16-bit samples is stored as 6 consecutive 32-bit BRAM words.

> The data-ready flag paces acquisition, so the rate is the sensor's own: 98.23 Hz measured, against 104 Hz nominal.

### 2.2 Grip and recording protocol  (~30 s)
**On screen:** Camera shot of the hand-held IMU board, then laid flat with X, Y, Z arrows overlaid, Z pointing down into the table. Then the hand drawing each shape in a vertical plane: circle, square, triangle, stroke, with the fixed start point marked and a clockwise arrow. Short clips of two idle variants (pick up and put down, abandoned start). Caption: "4 s capture · about 1 s still lead-in · 5 idle variants".
**Narration:**
> The board is hand-held with a fixed grip; lying flat, its Z axis points down. Shapes are drawn in a vertical plane with a stiff wrist, from a fixed start point and clockwise, to keep class signatures consistent between users.

> Each recording is a 4-second capture with about 1 second of still lead-in, so the filter transient dies out before the motion starts. Idle has 5 variants, such as pick-up and put-down or an abandoned start.

### 2.3 Users, counts and split  (~35 s)
**On screen:** The bar chart of recordings per class, train+val (users A, B, D, 60 per class) versus test (user C, 20 per class). Then a split diagram: "480 recordings → 400 cued + 80 freestyle · split by recording, before windowing · user C = test (100) · A, B, D → 60 % train / 40 % validation, stratified, seed 1234 · freestyle: robustness only".
**Figure:** `figures/01_dataset_counts.png`
**Narration:**
> Users A to D recorded on one day in two blocks each, in rotating order, so drift over the day is spread over users and classes. With a freestyle block, this gives 400 cued recordings, 80 per class, and 80 freestyle.

> The split is by recording, before windowing, because overlapping windows of one recording in two sets would leak. User C is the test set, never trained on, so test accuracy is a new-user result; A, B and D are split 60/40 into training and validation.

### 2.4 Windowing, normalization and augmentation  (~30 s)
**On screen:** One recording trace with a 256-frame box ("256 frames = 2.61 s") sliding in steps of 26 frames ("hop 26 frames = 265 ms"). Then a summary slide: "700 test windows · 840 validation windows · per-channel mean/std from training data only (CNN: normalization inside the kernel) · augmentation: time stretch 0.8–1.2, rotation ±15°".
**Narration:**
> A window is 256 frames, 2.61 s, so that a complete gesture after the lead-in fits inside one window. The hop of 26 frames, 265 ms, also sets the live decision rate.

> Per-channel mean and standard deviation come from the training data only. Augmentation applies a time stretch of 0.8 to 1.2 for speed differences and a rotation of up to 15° for grip variation.

**Hand-off:** The same training recordings also define the filter specification.
